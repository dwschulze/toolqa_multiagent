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

        self._save_solve_question_log()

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
                msg = f'Invalid Action {action_type}'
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
            examples=self.react_examples,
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

    def normalized_match(self, answer, key) -> bool:
        return self.normalize_answer(str(answer)) == self.normalize_answer(str(key))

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
FLIGHT_FEWSHOT = """Question: How many extra minutes did the DL1575 flight take from ATL to MCO on 2022-01-12?
Thought 1: This question asks about the delay of a specific flight. I need to query the flight database to get information about flight DL1575 from ATL to MCO on 2022-01-12.
Action 1: ExecuteSQL[SELECT DepDelay, ArrDelay FROM flights.flights_data WHERE Flight_Number_Marketing_Airline = '1575' AND FlightDate = '2022-01-12' AND Origin = 'ATL' AND Dest = 'MCO']
Observation 1: Successfully executed query. Retrieved: DepDelay: -7.0, ArrDelay: -17.0
Thought 2: The question asks for "extra minutes," which means I need to calculate how much longer the flight took than scheduled. The departure delay was -7.0 minutes (early) and the arrival delay was -17.0 minutes (early). To find the extra time, I need to calculate ArrDelay - DepDelay.
Action 2: Calculate[(-17)-(-7)]
Observation 2: -10
Thought 3: A value of -10 means the flight arrived 10 minutes earlier than expected relative to its departure time. The flight took 10 fewer minutes than scheduled, not extra.
Action 3: Finish[-10]
Observation 3: Answer is CORRECT

Question: What was the destination of the longest flight departing from ORD on 2022-01-15?
Thought 1: I need to find the longest flight from ORD on 2022-01-15. The "longest" flight likely refers to the one with the greatest distance.
Action 1: ExecuteSQL[SELECT Dest, Distance FROM flights.flights_data WHERE Origin = 'ORD' AND FlightDate = '2022-01-15' ORDER BY Distance DESC LIMIT 1]
Observation 1: Successfully executed query. Retrieved: Dest: LAX, Distance: 1744.0
Thought 2: According to the data, the longest flight from ORD on 2022-01-15 was to LAX (Los Angeles) with a distance of 1744 miles.
Action 2: Finish[LAX]
Observation 2: Answer is CORRECT

Question: How many flights were cancelled from SFO on 2022-01-18?
Thought 1: I need to count the number of cancelled flights from SFO on 2022-01-18. In the flights table, the "Cancelled" column likely indicates whether a flight was cancelled (probably with 1 for cancelled and 0 for not cancelled).
Action 1: ExecuteSQL[SELECT COUNT(*) AS CancelledCount FROM flights.flights_data WHERE Origin = 'SFO' AND FlightDate = '2022-01-18' AND Cancelled = 1]
Observation 1: Successfully executed query. Retrieved: CancelledCount: 35
Thought 2: There were 35 flights cancelled from SFO on 2022-01-18.
Action 2: Finish[35]
Observation 2: Answer is CORRECT

Question: What's the average departure delay for American Airlines flights from DFW to SEA in January 2022?
Thought 1: I need to find the average departure delay for American Airlines flights on the DFW to SEA route in January 2022. I should look for the airline code for American Airlines, which is likely "AA".
Action 1: ExecuteSQL[SELECT AVG(DepDelay) AS AvgDelay FROM flights.flights_data WHERE Origin = 'DFW' AND Dest = 'SEA' AND IATA_Code_Marketing_Airline = 'AA' AND Year = 2022 AND Month = 1]
Observation 1: Successfully executed query. Retrieved: AvgDelay: 12.75
Thought 2: The average departure delay for American Airlines flights from DFW to SEA in January 2022 was 12.75 minutes.
Action 2: Finish[12.75]
Observation 2: Answer is CORRECT

Question: What was the departure time of the AA2319 flight from MIA to LAS on 2022-06-05?
Thought 1: This question is asking about the departure time of a specific flight. I need to query the database for the departure time (DepTime) of flight AA2319 from MIA to LAS on 2022-06-05.
Action 1: ExecuteSQL[SELECT DepTime FROM flights.flights_data WHERE Flight_Number_Marketing_Airline = '2319' AND FlightDate = '2022-06-05' AND Origin = 'MIA' AND Dest = 'LAS']
Observation 1: DepTime: 2143.0
Thought 2: The departure time is stored as 2143.0, which is in 24-hour format as HHMM. For flight departure time questions, I should format the answer exactly as HH:MM in 24-hour format, not converting to AM/PM. So 2143 should be formatted as 21:43.
Action 2: Finish[21:43]
Observation 2: Answer is CORRECT

Question: What was the departure time of the F9124 flight from JAX to SJU on 2022-02-28?
Thought 1: This question is asking about the departure time of flight F9124 from JAX to SJU. In airline naming conventions, the first two characters often represent the airline code (F9 for Frontier Airlines) and the remaining digits represent the actual flight number (124). To query this correctly, I need to separate these components.
Action 1: ExecuteSQL[SELECT DepTime FROM flights_data WHERE Flight_Number_Marketing_Airline = '124' AND IATA_Code_Marketing_Airline = 'F9' AND FlightDate = '2022-02-28' AND Origin = 'JAX' AND Dest = 'SJU']
Observation 1: DepTime: 1456.0
Thought 2: The departure time is stored as 1456.0, which is in 24-hour format as HHMM. For flight departure time questions, I should format the answer exactly as HH:MM in 24-hour format, not converting to AM/PM. So 1456 should be formatted as 14:56.
Action 2: Finish[14:56]

Question: Was the flight DL5097 from MLU to ATL cancelled on 2022-02-05?
Thought 1: This question is asking whether a specific flight was cancelled. For flight cancellation questions, I need to check the "Cancelled" column in the flights_data table. In this database, cancellation is indicated by a value of 1 (cancelled) or 0 (not cancelled) in the Cancelled column.
Action 1: ExecuteSQL[SELECT Cancelled FROM flights.flights_data WHERE Flight_Number_Marketing_Airline = '5097' AND FlightDate = '2022-02-05' AND Origin = 'MLU' AND Dest = 'ATL']
Observation 1: Cancelled: 0
Thought 2: The Cancelled column shows a value of 0, which means the flight was not cancelled. For yes/no questions about flight cancellations, I should answer with "Yes" if Cancelled = 1 or "No" if Cancelled = 0.
Action 2: Finish[No]
Observation 2: Answer is CORRECT

Question: What is the flight number of the SkyWest Airlines Inc. flight from IAH to PIB on 2022-06-24?
Thought 1: This question asks for the flight number of a SkyWest Airlines Inc. flight on a specific route and date. For airline company name questions, I need to be careful with the IATA code. Let me first check which flights match these criteria without assuming the airline code.
Action 1: ExecuteSQL[SELECT Flight_Number_Marketing_Airline, IATA_Code_Marketing_Airline, Marketing_Airline_Network FROM flights.flights_data WHERE Origin = 'IAH' AND Dest = 'PIB' AND FlightDate = '2022-06-24']
Observation 1: Flight_Number_Marketing_Airline: 5107, IATA_Code_Marketing_Airline: UA, Marketing_Airline_Network: United Air Lines Inc.
Thought 2: I see a flight with number 5107 operated on this route, but the marketing airline shows as United Airlines (UA), not SkyWest Airlines. I need to check if SkyWest might be the operating airline for this flight, as regional carriers often operate flights marketed by major airlines.
Action 2: ExecuteSQL[SELECT Flight_Number_Marketing_Airline, Operating_Airline FROM flights.flights_data WHERE Origin = 'IAH' AND Dest = 'PIB' AND FlightDate = '2022-06-24']
Observation 2: Flight_Number_Marketing_Airline: 5107, Operating_Airline: SkyWest Airlines Inc.
Thought 3: Now I understand. Flight 5107 is marketed by United Airlines (UA) but operated by SkyWest Airlines Inc. When asked about a flight by a specific airline, I need to check both the marketing airline and operating airline columns. In this case, 5107 is the flight number of the SkyWest-operated flight from IAH to PIB on 2022-06-24.
Action 3: Finish[5107]
Observation 3: Answer is CORRECT

Question: How long was the different between the CRS recorded departure time and actual departure time of the DL5273 flight from JFK to CVG on 2022-03-29?
Thought 1: This question is asking about the difference between scheduled and actual departure times. For questions about departure delays or time differences, I should use the DepDelay column in the flights_data table. This column specifically stores the difference between the scheduled (CRS) departure time and the actual departure time in minutes.
Action 1: ExecuteSQL[SELECT DepDelay FROM flights.flights_data WHERE Flight_Number_Marketing_Airline = '5273' AND FlightDate = '2022-03-29' AND Origin = 'JFK' AND Dest = 'CVG']
Observation 1: DepDelay: -5.0
Thought 2: The DepDelay value is -5.0 minutes, which means the flight departed 5 minutes earlier than scheduled. For questions about time differences, I should report the absolute value of the difference (5 minutes) rather than the signed value (-5 minutes) unless specifically asked about early or late departures.
Action 2: Finish[5]
Observation 2: Answer is CORRECT

Question: How long was the different between the CRS recorded departure time and actual departure time of the B6792 flight from TPA to BOS on 2022-01-13?
Thought 1: This question is asking about departure delay for flight B6792. I need to understand that for all flight designations, the first 2 characters represent the airline code (B6 in this case for JetBlue), and the remaining digits are the actual flight number (792). This pattern applies to all flight-related questions in this database.
Action 1: ExecuteSQL[SELECT DepDelay FROM flights_data WHERE Flight_Number_Marketing_Airline = '792' AND IATA_Code_Marketing_Airline = 'B6' AND FlightDate = '2022-01-13' AND Origin = 'TPA' AND Dest = 'BOS']
Observation 1: DepDelay: 10.0
Thought 2: The DepDelay value is 10.0 minutes, which means the flight departed 10 minutes later than scheduled. For questions about time differences, I should report the value as it appears in the database, maintaining the decimal format.
Action 2: Finish[10.0]
Observation 2: Answer is CORRECT

Question: How long did UA3449 delay when arrival on 2022-03-24?
Thought 1: This question is asking about the arrival delay of a specific flight. For questions about arrival delays, I need to use the ArrDelay column in the flights_data table, which gives the difference in minutes between scheduled and actual arrival times.
Action 1: ExecuteSQL[SELECT ArrDelay FROM flights.flights_data WHERE Flight_Number_Marketing_Airline = '3449' AND FlightDate = '2022-03-24']
Observation 1: ArrDelay: 15.0
Thought 2: The ArrDelay is 15.0 minutes, which means the flight arrived 15 minutes later than scheduled. For numerical answers involving decimal values in this database, I should maintain the exact format from the database including the decimal point and trailing zeros.
Action 2: Finish[15.0]
Observation 2: Answer is CORRECT

Question: How many extra minutes did the WN2522 flight take from ECP to ATL on 2022-03-27?
Thought 1: This question is asking about "extra minutes" for a flight, which refers to how much longer or shorter the actual flight time was compared to the scheduled time. I need to find both departure and arrival delays to calculate this.
Action 1: ExecuteSQL[SELECT DepDelay, ArrDelay FROM flights.flights_data WHERE Flight_Number_Marketing_Airline = '2522' AND FlightDate = '2022-03-27' AND Origin = 'ECP' AND Dest = 'ATL']
Observation 1: DepDelay: 15.0, ArrDelay: 5.0
Thought 2: To calculate extra minutes, I need to determine if the flight made up time or took longer than expected. This is calculated by the difference between arrival delay and departure delay (ArrDelay - DepDelay). 
Action 2: Calculate[5 - 15]
Observation 2: -10
Thought 3: The result of 5 - 15 is -10, which means the flight arrived 10 minutes earlier than expected relative to its departure time. It made up 10 minutes in the air. For questions about extra minutes, I should include the decimal point and trailing zero to match the format of the database, even when the calculation result is a whole number.
Action 3: Finish[-10.0]
Observation 3: Answer is CORRECT

Question: What was the local arrival time of the NK143 flight from BQN to MCO on 2022-02-16?
Thought 1: This question is asking about the local arrival time of a specific flight. For questions about arrival times, I need to query the ArrTime column from the flights_data table. In this database, arrival times are stored in 24-hour format as HHMM.
Action 1: ExecuteSQL[SELECT ArrTime FROM flights.flights_data WHERE Flight_Number_Marketing_Airline = '143' AND FlightDate = '2022-02-16' AND Origin = 'BQN' AND Dest = 'MCO']
Observation 1: ArrTime: 552.0
Thought 2: The ArrTime value is 552.0, which represents 5:52 in the morning (05:52) in 24-hour format. For time-related questions, I should format the answer as "H:MM" for hours before 10:00, and "HH:MM" for times after 10:00, without AM/PM designation. So 552.0 should be formatted as "5:52".
Action 2: Finish[5:52]
Observation 2: Answer is CORRECT

Question: What was the CRS-recorded arrival time of the AA2733 flight from DFW to LAX on 2022-01-30?
Thought 1: This question is asking about the scheduled arrival time (CRS-recorded) rather than the actual arrival time. For questions about scheduled arrival times, I need to query the CRSArrTime column in the flights_data table.
Action 1: ExecuteSQL[SELECT CRSArrTime FROM flights.flights_data WHERE Flight_Number_Marketing_Airline = '2733' AND FlightDate = '2022-01-30' AND Origin = 'DFW' AND Dest = 'LAX']
Observation 1: CRSArrTime: 2359
Thought 2: The CRSArrTime value is 2359, which represents 23:59 (11:59 PM) in 24-hour format. For these time-related questions, I need to format the time in HH:MM format with a colon separator. If the time is exactly midnight (0000), I should represent it as 0:00.
Action 2: Finish[23:59]
Observation 2: Answer is CORRECT

Question: How long was the flight UA1855 from DEN to ORD on 2022-02-15?
Thought 1: This question is asking about the flight duration of UA1855 from DEN to ORD on 2022-02-15. When asking about how long a flight was, I should use the AirTime column, which represents the actual time in minutes that the aircraft spent in the air. This is different from ActualElapsedTime, which includes taxi time.
Action 1: ExecuteSQL[SELECT AirTime FROM flights.flights_data WHERE Flight_Number_Marketing_Airline = '1855' AND FlightDate = '2022-02-15' AND Origin = 'DEN' AND Dest = 'ORD']
Observation 1: AirTime: 125.0
Thought 2: The flight UA1855 from DEN to ORD on 2022-02-15 had an air time of 125 minutes.
Action 2: Finish[125]
Observation 2: Answer is CORRECT

Question: How many minutes did the DL3538 flight take to taxi in on 2022-06-26?
Thought 1: This question is asking about taxi-in time for a specific flight. For questions about taxi times, I should use the TaxiIn column in the flights_data table, which represents the time in minutes taken by the aircraft to taxi from touchdown to arrival at the gate.
Action 1: ExecuteSQL[SELECT TaxiIn FROM flights.flights_data WHERE Flight_Number_Marketing_Airline = '3538' AND FlightDate = '2022-06-26']
Observation 1: TaxiIn: 3.0
TaxiIn: 4.0
TaxiIn: 13.0
Thought 2: I see multiple results for flight DL3538 on 2022-06-26, which indicates that this flight number operated multiple times on that date. When a question asks about a specific flight without additional details to distinguish between multiple instances, I should use the first result (3.0 minutes). This is because the first record typically corresponds to the first flight of the day with that flight number.
Action 2: Finish[3]
Observation 2: Answer is CORRECT

Question: What information does flight UA456 have in the database for 2022-04-15?
Thought 1: This is a query about flight UA456. For ALL flight-related queries, I need to properly interpret the flight designator by separating the airline code from the flight number. The standard pattern is that the first 2 characters represent the airline code (UA for United Airlines in this case) and the remaining digits are the actual flight number (456). To ensure accurate results, I must ALWAYS include both the Flight_Number_Marketing_Airline and IATA_Code_Marketing_Airline in my query for any flight-specific question.
Action 1: ExecuteSQL[SELECT * FROM flights_data WHERE Flight_Number_Marketing_Airline = '456' AND IATA_Code_Marketing_Airline = 'UA' AND FlightDate = '2022-04-15']
Observation 1: [Database results would appear here]
Thought 2: [Reasoning about results]
Action 2: [Next step based on results]

Question: What was the CRS-recorded arrival time of the G42148 flight from SAV to CVG on 2022-07-08?
Thought 1: This question is asking about the scheduled arrival time (CRS-recorded) of flight G42148. I need to parse the flight designator - G4 is the airline code (Allegiant Air) and 2148 is the flight number. I should query the CRSArrTime column.
Action 1: ExecuteSQL[SELECT CRSArrTime FROM flights_data WHERE Flight_Number_Marketing_Airline = '2148' AND IATA_Code_Marketing_Airline = 'G4' AND FlightDate = '2022-07-08' AND Origin = 'SAV' AND Dest = 'CVG']
Observation 1: CRSArrTime: 805
Thought 2: The CRSArrTime value is 805, which represents 8:05 AM in 24-hour format. For time formatting, I should use the format H:MM for hours 0-9 (single digit) and HH:MM for hours 10-23 (double digit). This means I should NOT include a leading zero for single-digit hours. So 805 should be formatted as 8:05, not 08:05.
Action 2: Finish[8:05]
Observation 2: Answer is CORRECT"""

# Define the prompt template
FLIGHT_PROMPTS = """Solve a question answering task with interleaving Thought, Action, Observation steps. 
Thought can reason about the current situation, and Action can be one of the following:
(1) ExecuteSQL[query], which executes an SQL query on the flights.flights_data table. You can select any columns you need and use SQL features like filtering, ordering, grouping, and aggregation.
(2) Calculate[expression], which evaluates a mathematical expression.
(3) Finish[answer], which returns the answer and finishes the task.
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
    num_correct = 0
    for question in questions:
        logger.info(f"\n\nquestion {question['id']}: {question['question']}")
        result = flight_agent.answer_question(question)
        results.append(result)
        logger.info(f"\nresult: {result}")
        if result['is_correct'] is True:
            num_correct += 1

    percentage = num_correct / len(results)
    logger.info(f"{percentage}% {num_correct} correct of {len(results)} questions.")
    flight_agent.log_max_token_count()

    return None
