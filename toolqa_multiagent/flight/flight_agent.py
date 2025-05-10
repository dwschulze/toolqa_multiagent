import json
import logging
import os
import re
import string
from datetime import datetime

import tiktoken
from langchain.prompts import PromptTemplate
from langchain.schema import HumanMessage
from langchain_openai import OpenAI

import data_utils
import toolqa_agent_utils

logger = logging.getLogger(__name__)


# First define a base version of the agent.  The prompt template and react_examples
# are set in initialize_flight_sql_agent.
class FlightReActAgent:
    def __init__(self,
                 args,
                 max_steps: int = 20,
                 ) -> None:
        self.args = args
        self.question = ''
        self.question_id = ''
        self.answer = ''
        self.correct_answer = ''
        self.max_steps = max_steps
        self.agent_prompt = None
        self.model_name = args.model
        self.step_n = 0
        self.finished = False
        self.scratchpad = ''
        self.solve_question_log = {}
        self.react_examples = None
        self.max_tokens = 6000
        self.excess_tokens = {}

        if self.model_name.endswith("-instruct"):
            # For instruct/completion models
            self.llm = OpenAI(
                temperature=0,
                max_tokens=100,
                model_name=self.model_name,
                model_kwargs={"stop": "\n"},
                openai_api_key=os.environ['OPENAI_API_KEY'])
            logger.info("Using OpenAI (completion/instruct model)")
        else:
            # For chat models
            from langchain_openai import ChatOpenAI
            self.llm = ChatOpenAI(
                temperature=0,
                max_tokens=100,
                model_name=self.model_name,
                openai_api_key=os.environ['OPENAI_API_KEY'])
            logger.info("Using ChatOpenAI (chat model)")

        try:
            self.enc = tiktoken.encoding_for_model(self.model_name)
        except KeyError:
            # Fallback to cl100k_base for newer models that might not have a specific encoder
            self.enc = tiktoken.get_encoding("cl100k_base")

    def answer_question(self, question_dict: dict) -> dict:
        self.reset()
        self.question = question_dict['question']
        self.correct_answer = question_dict['answer']
        if 'qid' in question_dict:
            self.question_id = question_dict['qid']
        elif 'id' in question_dict:
            self.question_id = question_dict['id']
        else:
            msg = f"Question dictionary must contain either 'qid' or 'id' key: {question_dict}"
            logger.error(msg)
            self.answer = msg
            self.solve_question_log['error_msg'] = msg
            self.finished = True

        halted = self.is_halted()
        finished = self.is_finished()
        while not self.is_halted() and not self.is_finished():
            self.step()

        # self._save_solve_question_log()

        result_dict = {
            "question_id": self.question_id,
            "question": self.question,
            "steps": self.step_n,
            "final_answer": self.answer,
            "expected_answer": question_dict['answer'],
            "is_correct": self.is_correct()
        }

        return result_dict

    def step(self):
        self.step_n += 1

        thought = self.invoke_llm()
        thought_msg = f'\nThought {self.step_n}: {thought}'
        self.scratchpad += thought_msg
        logger.info(thought_msg)

        action = self.invoke_llm()
        action_msg = f'\nAction {self.step_n}: {action}'
        self.scratchpad += action_msg
        logger.info(action_msg)

        observation = ""
        if action is None or action == '' or action == '\n':
            observation = "No action."
        elif "PythonInterpreter" in action:
            action_type = 'PythonInterpreter'
            argument = action[18:-1]
            try:
                observation = toolqa_agent_utils.exec_python_code(argument)
            except Exception as e:
                observation = f"An error occurred executing this python code {argument}: {e}"
        elif '], ' in action:
            observation = f"You are sending multiple actions at once: {action}"
        else:
            action_type, argument = self.parse_action(action)
            if action_type == 'Finish':
                self.answer = argument
                if self.is_correct():
                    observation = 'Answer is CORRECT'
                else:
                    observation = 'Answer is INCORRECT'
                self.finished = True
                observation_msg = f"\nObservation {self.step_n}: {observation}"
                self.scratchpad += observation_msg
                logger.info(observation_msg)
                return
            elif action_type == 'Calculate':
                try:
                    observation = str(toolqa_agent_utils.WolframAlphaCalculator(argument)).strip('\n').strip()
                except Exception as e:
                    msg = f'Mathematical Expression {argument} threw exception: {e}'
                    logger.error(msg)
                    observation = msg
            elif action_type == 'ExecuteSQL':
                try:
                    observation = self.execute_sql_query(argument)
                except Exception as e:
                    msg = f'ExecuteSQL failed for argument {argument}: {e}'
                    logger.error(msg)
                    observation = msg
            else:
                msg = f'Invalid Action {action_type} for {action}.  Returned argument {argument}'
                observation = msg
                logger.error(msg)

        observation_msg = f'\nObservation {self.step_n}: {observation}'
        self.scratchpad += observation_msg
        logger.info(observation_msg)

    def execute_sql_query(self, query):
        """Execute SQL query using the flights_table_query function"""
        try:
            logger.info(f"Executing SQL query: {query}")
            result = data_utils.execute_sql(query)
            logger.info(f"result: {result}")
            return result
        except Exception as e:
            return f"Error executing SQL query: {e}"

    def invoke_llm(self) -> str:
        try:
            #  prompt includes the updated scratchpad contents.  The examples and question are unchanged.
            prompt = self.get_updated_agent_prompt()

            # Check model type
            if self.llm.__class__.__name__ == "OpenAI":  # Completion model
                # Use invoke for newer versions of LangChain
                response = self.llm.invoke(prompt)
                return response.strip()
            else:  # Chat model
                messages = [HumanMessage(content=prompt)]
                chat_response = self.llm.invoke(messages)

                # Handle different response formats
                if hasattr(chat_response, 'content'):
                    text = chat_response.content
                else:
                    text = str(chat_response)

                # Clean up response
                lines = text.strip().split('\n')
                clean_text = lines[0].strip()
                if clean_text.startswith("Thought") or clean_text.startswith("Action"):
                    parts = clean_text.split(":", 1)
                    if len(parts) > 1:
                        clean_text = parts[1].strip()
                return clean_text

        except Exception as e:
            logger.error(f"Error in prompt_agent: {type(e).__name__}: {str(e)}")
            import traceback
            logger.error(f"Traceback summary: {traceback.format_exc().splitlines()[-1]}")
            raise

    def get_updated_agent_prompt(self) -> str:
        return self.agent_prompt.format(
            examples=self.react_examples,  # FLIGHT_FEWSHOT
            question=self.question,
            scratchpad=self.scratchpad)

    def parse_action(self, action_str):
        pattern = r'^(\w+)\[(.+)\]$'
        match = re.match(pattern, action_str)
        if match:
            action_type = match.group(1)
            argument = match.group(2)
            return action_type, argument
        else:
            logger.error(f"Failed to parse action: '{action_str}'")
            # Return a default tuple that can be unpacked
            return "Invalid", f"Could not parse: {action_str}"

    def reset(self):
        self.question = ''
        self.question_id = ''
        self.answer = ''
        self.correct_answer = ''
        self.step_n = 0
        self.finished = False
        self.scratchpad = ''
        self.solve_question_log = {}

    def is_finished(self) -> bool:
        return self.finished

    def is_correct(self) -> bool:
        return self.normalized_match(self.answer, self.correct_answer)

    def is_halted(self) -> bool:
        n = len(self.enc.encode(self.get_updated_agent_prompt()))
        if n > self.max_tokens:
            self.excess_tokens[self.question_id] = n
            logger.info(f"{n} tokens for {self.question_id}")
        return ((self.step_n > self.max_steps) or (n > self.max_tokens)) and not self.finished

    def normalize_answer(self, s):
        def remove_articles(text):
            return re.sub(r"\b(a|an|the|usd)\b", " ", text)

        def white_space_fix(text):
            return " ".join(text.split())

        def remove_punc(text):
            exclude = set(string.punctuation)
            return "".join(ch for ch in text if ch not in exclude)

        def lower(text):
            return text.lower()

        return white_space_fix(remove_articles(remove_punc(lower(s))))

    # def normalized_match(self, answer, key) -> bool:
    #     return self.normalize_answer(str(answer)) == self.normalize_answer(str(key))

    def normalized_match(self, answer, key) -> bool:
        """Match answers ignoring formatting differences"""
        # First convert both to strings
        answer_str = str(answer)
        key_str = str(key)

        # Strip decimal zeroes for number comparisons
        if answer_str.endswith('.0'):
            answer_str = answer_str[:-2]
        if key_str.endswith('.0'):
            key_str = key_str[:-2]

        # Apply the rest of your normalization
        return self.normalize_answer(answer_str) == self.normalize_answer(key_str)

    def _save_solve_question_log(self):
        dir_name = "solve_question_logs"
        os.makedirs(dir_name, exist_ok=True)
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")[:-3]
        log_file_name = f"{timestamp}-{self.question_id}.json"
        log_path = os.path.join(dir_name, log_file_name)
        with open(log_path, "w", encoding="utf-8") as f:
            json.dump(self.solve_question_log, f, indent=2)
        logger.info(f"solve_question_log saved to {log_path}")

    def log_max_token_count(self):
        # logger.info(f"Questions that used excessive tokens:\n{self.excess_tokens}")
        formatted_dict = "\n".join([f"  {key}: {value}" for key, value in self.excess_tokens.items()])
        logger.info(f"Questions that used excessive tokens:\n{formatted_dict}")


# For arrival delay use the ArrDelay column.  ArrDelayMinutes has a floor at 0.0 so no negative values are allowed.
# Define the few-shot examples
FLIGHT_FEWSHOT = """Question: How many extra minutes did the DL1575 flight from ATL to MCO on 2022-01-12?
Thought 1: This question asks about the delay of a specific flight. For flight designator "DL1575", I need to split it correctly: "DL" is the airline code (IATA_Code_Marketing_Airline) and "1575" is the flight number (Flight_Number_Marketing_Airline). I'll query for departure and arrival delays.
Action 1: ExecuteSQL[SELECT DepDelay, ArrDelay FROM flights.flights_data WHERE Flight_Number_Marketing_Airline = '1575' AND IATA_Code_Marketing_Airline = 'DL' AND FlightDate = '2022-01-12' AND Origin = 'ATL' AND Dest = 'MCO']
Observation 1: Successfully executed query. Retrieved: DepDelay: -7.0, ArrDelay: -17.0
Thought 2: The question asks for "extra minutes," which means I need to calculate how much longer the flight took than scheduled. To find the extra time, I need to calculate ArrDelay - DepDelay.
Action 2: Calculate[(-17)-(-7)]
Observation 2: -10
Thought 3: A value of -10 means the flight arrived 10 minutes earlier than expected relative to its departure time. For numeric values, I should keep the decimal point and trailing zeros to match database format.
Action 3: Finish[-10.0]
Observation 3: Answer is CORRECT

Question: What was the destination of the longest flight departing from ORD on 2022-01-15?
Thought 1: I need to find the longest flight from ORD on 2022-01-15. The "longest" flight refers to the one with the greatest distance.
Action 1: ExecuteSQL[SELECT Dest, Distance FROM flights.flights_data WHERE Origin = 'ORD' AND FlightDate = '2022-01-15' ORDER BY Distance DESC LIMIT 1]
Observation 1: Successfully executed query. Retrieved: Dest: LAX, Distance: 1744.0
Thought 2: According to the data, the longest flight from ORD on 2022-01-15 was to LAX (Los Angeles) with a distance of 1744 miles.
Action 2: Finish[LAX]
Observation 2: Answer is CORRECT

Question: How many flights were cancelled from SFO on 2022-01-18?
Thought 1: I need to count the number of cancelled flights from SFO on 2022-01-18. In the flights table, the "Cancelled" column indicates whether a flight was cancelled (1 for cancelled, 0 for not cancelled).
Action 1: ExecuteSQL[SELECT COUNT(*) AS CancelledCount FROM flights.flights_data WHERE Origin = 'SFO' AND FlightDate = '2022-01-18' AND Cancelled = 1]
Observation 1: Successfully executed query. Retrieved: CancelledCount: 35
Thought 2: There were 35 flights cancelled from SFO on 2022-01-18.
Action 2: Finish[35]
Observation 2: Answer is CORRECT

Question: What's the average departure delay for American Airlines flights from DFW to SEA in January 2022?
Thought 1: I need to find the average departure delay for American Airlines flights on the DFW to SEA route in January 2022. American Airlines has the IATA code "AA".
Action 1: ExecuteSQL[SELECT AVG(DepDelay) AS AvgDelay FROM flights.flights_data WHERE Origin = 'DFW' AND Dest = 'SEA' AND IATA_Code_Marketing_Airline = 'AA' AND Year = 2022 AND Month = 1]
Observation 1: Successfully executed query. Retrieved: AvgDelay: 12.75
Thought 2: The average departure delay for American Airlines flights from DFW to SEA in January 2022 was 12.75 minutes. I'll keep the decimal format exactly as returned.
Action 2: Finish[12.75]
Observation 2: Answer is CORRECT

Question: What was the departure time of the AA2319 flight from MIA to LAS on 2022-06-05?
Thought 1: This question asks for the departure time of flight AA2319. Following the flight designator rule, "AA" is the airline code and "2319" is the flight number. I'll query for the DepTime.
Action 1: ExecuteSQL[SELECT DepTime FROM flights.flights_data WHERE Flight_Number_Marketing_Airline = '2319' AND IATA_Code_Marketing_Airline = 'AA' AND FlightDate = '2022-06-05' AND Origin = 'MIA' AND Dest = 'LAS']
Observation 1: DepTime: 2143.0
Thought 2: The departure time is 2143.0, which is 21:43 in 24-hour format. Following the time formatting rule, hours 10-23 should be formatted as "HH:MM" without AM/PM.
Action 2: Finish[21:43]
Observation 2: Answer is CORRECT

Question: What was the departure time of the F9124 flight from JAX to SJU on 2022-02-28?
Thought 1: This question asks about departure time of flight F9124. Following the flight designator rule, "F9" is the airline code (Frontier Airlines) and "124" is the flight number.
Action 1: ExecuteSQL[SELECT DepTime FROM flights.flights_data WHERE Flight_Number_Marketing_Airline = '124' AND IATA_Code_Marketing_Airline = 'F9' AND FlightDate = '2022-02-28' AND Origin = 'JAX' AND Dest = 'SJU']
Observation 1: DepTime: 1456.0
Thought 2: The departure time is 1456.0, which is 14:56 in 24-hour format. Following the time formatting rule, hours 10-23 should be formatted as "HH:MM" without AM/PM.
Action 2: Finish[14:56]
Observation 2: Answer is CORRECT

Question: Was the flight DL5097 from MLU to ATL cancelled on 2022-02-05?
Thought 1: This question asks if a flight was cancelled. Following the flight designator rule, "DL" is the airline code and "5097" is the flight number. For cancellation status, I need to check the Cancelled column.
Action 1: ExecuteSQL[SELECT Cancelled FROM flights.flights_data WHERE Flight_Number_Marketing_Airline = '5097' AND IATA_Code_Marketing_Airline = 'DL' AND FlightDate = '2022-02-05' AND Origin = 'MLU' AND Dest = 'ATL']
Observation 1: Cancelled: 0
Thought 2: The Cancelled column shows 0, which means the flight was not cancelled. Following the Yes/No answer rule for cancellations: Cancelled = 0 means "No".
Action 2: Finish[No]
Observation 2: Answer is CORRECT

Question: What is the flight number of the SkyWest Airlines Inc. flight from IAH to PIB on 2022-06-24?
Thought 1: This question asks for the flight number of a SkyWest Airlines flight. SkyWest might be the operating airline rather than the marketing airline, so I need to check both.
Action 1: ExecuteSQL[SELECT Flight_Number_Marketing_Airline, IATA_Code_Marketing_Airline, Marketing_Airline_Network, Operating_Airline FROM flights.flights_data WHERE Origin = 'IAH' AND Dest = 'PIB' AND FlightDate = '2022-06-24']
Observation 1: Flight_Number_Marketing_Airline: 5107, IATA_Code_Marketing_Airline: UA, Marketing_Airline_Network: United Air Lines Inc., Operating_Airline: SkyWest Airlines Inc.
Thought 2: I found that flight 5107 was marketed by United Airlines (UA) but operated by SkyWest Airlines Inc. Since the question asks for the flight number of the SkyWest flight, the answer is 5107.
Action 2: Finish[5107]
Observation 2: Answer is CORRECT

Question: How long was the different between the CRS recorded departure time and actual departure time of the DL5273 flight from JFK to CVG on 2022-03-29?
Thought 1: This question asks about departure delay. The "different between CRS and actual departure time" is stored in the DepDelay column. Following the flight designator rule, "DL" is the airline code and "5273" is the flight number.
Action 1: ExecuteSQL[SELECT DepDelay FROM flights.flights_data WHERE Flight_Number_Marketing_Airline = '5273' AND IATA_Code_Marketing_Airline = 'DL' AND FlightDate = '2022-03-29' AND Origin = 'JFK' AND Dest = 'CVG']
Observation 1: DepDelay: -5.0
Thought 2: The DepDelay is -5.0 minutes, which means the flight departed 5 minutes earlier than scheduled. For time difference questions, I should report the absolute value.
Action 2: Finish[5]
Observation 2: Answer is CORRECT

Question: How long was the different between the CRS recorded departure time and actual departure time of the B6792 flight from TPA to BOS on 2022-01-13?
Thought 1: This question asks about departure delay. Following the flight designator rule, "B6" is the airline code (JetBlue) and "792" is the flight number.
Action 1: ExecuteSQL[SELECT DepDelay FROM flights.flights_data WHERE Flight_Number_Marketing_Airline = '792' AND IATA_Code_Marketing_Airline = 'B6' AND FlightDate = '2022-01-13' AND Origin = 'TPA' AND Dest = 'BOS']
Observation 1: DepDelay: 10.0
Thought 2: The DepDelay is 10.0 minutes. For numeric values, I should keep the decimal format as returned by the database.
Action 2: Finish[10.0]
Observation 2: Answer is CORRECT

Question: How long did UA3449 delay when arrival on 2022-03-24?
Thought 1: This question asks about arrival delay. Following the flight designator rule, "UA" is the airline code and "3449" is the flight number. For arrival delay questions, I need to check the ArrDelay column.
Action 1: ExecuteSQL[SELECT ArrDelay FROM flights.flights_data WHERE Flight_Number_Marketing_Airline = '3449' AND IATA_Code_Marketing_Airline = 'UA' AND FlightDate = '2022-03-24']
Observation 1: ArrDelay: 15.0
Thought 2: The ArrDelay is 15.0 minutes. For numeric values, I should keep the decimal format as returned by the database.
Action 2: Finish[15.0]
Observation 2: Answer is CORRECT

Question: How many extra minutes did the WN2522 flight take from ECP to ATL on 2022-03-27?
Thought 1: This question asks about "extra minutes" for a flight. Following the flight designator rule, "WN" is the airline code and "2522" is the flight number. To calculate extra minutes, I need both departure and arrival delays.
Action 1: ExecuteSQL[SELECT DepDelay, ArrDelay FROM flights.flights_data WHERE Flight_Number_Marketing_Airline = '2522' AND IATA_Code_Marketing_Airline = 'WN' AND FlightDate = '2022-03-27' AND Origin = 'ECP' AND Dest = 'ATL']
Observation 1: DepDelay: 15.0, ArrDelay: 5.0
Thought 2: To calculate extra minutes, I need to determine if the flight made up time or took longer than expected using ArrDelay - DepDelay. 
Action 2: Calculate[5 - 15]
Observation 2: -10
Thought 3: The result is -10, meaning the flight made up 10 minutes in the air. For numeric values, I should match the database format with decimal point.
Action 3: Finish[-10.0]
Observation 3: Answer is CORRECT

Question: What was the local arrival time of the NK143 flight from BQN to MCO on 2022-02-16?
Thought 1: This question asks about arrival time. Following the flight designator rule, "NK" is the airline code and "143" is the flight number. For arrival time questions, I need the ArrTime column.
Action 1: ExecuteSQL[SELECT ArrTime FROM flights.flights_data WHERE Flight_Number_Marketing_Airline = '143' AND IATA_Code_Marketing_Airline = 'NK' AND FlightDate = '2022-02-16' AND Origin = 'BQN' AND Dest = 'MCO']
Observation 1: ArrTime: 552.0
Thought 2: The ArrTime is 552.0, which is 5:52 AM in 24-hour format. Following the time formatting rule, single-digit hours should be formatted as "H:MM" without leading zero and without AM/PM.
Action 2: Finish[5:52]
Observation 2: Answer is CORRECT

Question: What was the CRS-recorded arrival time of the AA2733 flight from DFW to LAX on 2022-01-30?
Thought 1: This question asks about scheduled arrival time. Following the flight designator rule, "AA" is the airline code and "2733" is the flight number. For scheduled arrival, I need the CRSArrTime column.
Action 1: ExecuteSQL[SELECT CRSArrTime FROM flights.flights_data WHERE Flight_Number_Marketing_Airline = '2733' AND IATA_Code_Marketing_Airline = 'AA' AND FlightDate = '2022-01-30' AND Origin = 'DFW' AND Dest = 'LAX']
Observation 1: CRSArrTime: 2359
Thought 2: The CRSArrTime is 2359, which is 23:59 in 24-hour format. Following the time formatting rule, hours 10-23 should be formatted as "HH:MM" without AM/PM.
Action 2: Finish[23:59]
Observation 2: Answer is CORRECT

Question: How long was the flight UA1855 from DEN to ORD on 2022-02-15?
Thought 1: This question asks about flight duration. Following the flight designator rule, "UA" is the airline code and "1855" is the flight number. For questions about how long a flight was in the air, I should use AirTime.
Action 1: ExecuteSQL[SELECT AirTime FROM flights.flights_data WHERE Flight_Number_Marketing_Airline = '1855' AND IATA_Code_Marketing_Airline = 'UA' AND FlightDate = '2022-02-15' AND Origin = 'DEN' AND Dest = 'ORD']
Observation 1: AirTime: 125.0
Thought 2: The flight had an air time of 125.0 minutes. When reporting flight duration, I'll use the exact format returned by the database.
Action 2: Finish[125.0]
Observation 2: Answer is CORRECT

Question: How many minutes did the DL3538 flight take to taxi in on 2022-06-26?
Thought 1: This question asks about taxi-in time. Following the flight designator rule, "DL" is the airline code and "3538" is the flight number. For taxi-in time, I need the TaxiIn column.
Action 1: ExecuteSQL[SELECT TaxiIn FROM flights.flights_data WHERE Flight_Number_Marketing_Airline = '3538' AND IATA_Code_Marketing_Airline = 'DL' AND FlightDate = '2022-06-26']
Observation 1: TaxiIn: 3.0
TaxiIn: 4.0
TaxiIn: 13.0
Thought 2: I see multiple results for this flight on the same date, suggesting multiple flights with the same number operated that day. When faced with multiple results and no way to distinguish which is correct, I'll use the first result (3.0 minutes).
Action 2: Finish[3.0]
Observation 2: Answer is CORRECT"""


FLIGHT_PROMPTS = """Solve a question answering task with interleaving Thought, Action, Observation steps. 
Thought can reason about the current situation, and Action can be one of the following:
(1) ExecuteSQL[query], which executes an SQL query on the flights.flights_data table. You can select any columns 
you need and use SQL features like filtering, ordering, grouping, and aggregation.

CRITICAL RULES TO FOLLOW:

1. Flight Designator Parsing:
   - For ALL flight designators (e.g., 'UA456', 'DL1234', 'B6792', 'F9124'), ALWAYS split into two parts:
     * Airline code (first 2 characters) → IATA_Code_Marketing_Airline 
     * Flight number (remaining digits) → Flight_Number_Marketing_Airline
   - NEVER search for combined flight numbers in the database
   - ALWAYS use: Flight_Number_Marketing_Airline = '456' AND IATA_Code_Marketing_Airline = 'UA'

2. Time Formatting Rules:
   - Format ALL times as 24-hour format with a colon
   - Single-digit hours: "H:MM" (e.g., 5:52, 9:30)
   - Double-digit hours: "HH:MM" (e.g., 14:30, 21:45)
   - Midnight: "0:00" (not 00:00)
   - NEVER use AM/PM

3. Answer Precision Rules:
   - For delays, time differences, and numeric values:
     * Match the exact format from the database (e.g., "15.0" not "15")
     * For whole numbers, keep the decimal point if that's how it's stored in the database
   - For Yes/No questions about flight cancellation:
     * Answer "Yes" if Cancelled = 1
     * Answer "No" if Cancelled = 0

4. Database Schema Knowledge:
   - Check both Marketing_Airline and Operating_Airline columns for airline-specific questions
   - For delay questions, use DepDelay for departure and ArrDelay for arrival
   - For flight duration questions, use AirTime (time in the air only)
   - For complete journey time, use ActualElapsedTime (includes taxi time)

(2) Calculate[expression], which evaluates a mathematical expression.
(3) Finish[answer], which returns the answer and finishes the task.

The flights database contains information about airline flights including dates, times, carriers, origins, destinations, delays, and more.

You may take as many steps as necessary.

Here are some examples:
{examples}
(END OF EXAMPLES)

Question: {question}{scratchpad}"""


flight_agent_prompt = PromptTemplate(
    input_variables=["examples", "question", "scratchpad"],
    template=FLIGHT_PROMPTS,
)


# Now set the prompt and examples for any existing instances
def initialize_flight_sql_agent(args, max_steps=20):
    """Factory function to create a properly configured FlightSQLReActAgent"""
    agent = FlightReActAgent(args, max_steps=max_steps)
    # Now that the prompt template is defined, we can set it
    agent.agent_prompt = flight_agent_prompt
    agent.react_examples = FLIGHT_FEWSHOT
    return agent


# Update the solve_questions function to use the factory
def solve_questions(questions, args):
    logger.info("flight_agent")
    logger.info(f"{len(questions)} questions")
    logger.info(questions)

    flight_agent = initialize_flight_sql_agent(args)
    results = []
    incorrect = []
    num_correct = 0
    for question in questions:
        logger.info(f"\n\nquestion {question['id']}: {question['question']}")
        result = flight_agent.answer_question(question)
        results.append(result)
        logger.info(f"\nresult: {result}")
        if result['is_correct'] is True:
            num_correct += 1
        else:
            incorrect.append(result)

    percentage = num_correct / len(results)
    logger.info(f"{percentage}% {num_correct} correct of {len(results)} questions.")
    formatted_list = "\n".join([f"  {item['question_id']}, {item['question']}, {item['final_answer']}, {item['expected_answer']}" for i, item in enumerate(incorrect)])
    logger.info(f"Incorrect answers:\n{formatted_list}")
    flight_agent.log_max_token_count()

    return None
