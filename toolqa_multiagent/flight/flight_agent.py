import logging
import os
import re
import string
from dataclasses import dataclass
from datetime import datetime
from typing import Dict, Optional, List, Tuple

import tiktoken
from langchain_core.prompts import PromptTemplate
from langchain_core.messages import HumanMessage
from langchain_openai import OpenAI

import data_utils
import toolqa_agent_utils

logger = logging.getLogger(__name__)
# models

# models
# GPT_35="gpt-3.5"
GPT_35_TURBO="gpt-3.5-turbo"
GPT_4O="gpt-4o"
GPT_4o_MINI="gpt-4o-mini"

# gpt_35_input = 0.0005 # dollars per 1K tokens
# gpt_35_output = 0.0015 # dollars per 1K tokens
gpt_35_turbo_prompt_cost = 0.0005 # dollars per 1K tokens
gpt_35_turbo_completion_cost = 0.0015 # dollars per 1K tokens
gpt_4o_prompt_cost = 0.0025 # dollars per 1K tokens
gpt_4o_completion_cost = 0.01 # dollars per 1K tokens

@dataclass
class TokenUsage:
    question_id: str
    prompt_tokens: int = 0
    completion_tokens: int = 0

    def add_tokens(self, prompt_tokens: int, completion_tokens: int):
        self.prompt_tokens += prompt_tokens
        self.completion_tokens += completion_tokens


# First define a base version of the agent.  The prompt template and react_examples
# are set in initialize_flight_sql_agent.
class FlightReActAgent:
    def __init__(self, args, max_steps: int = 20) -> None:
        if args.model not in [GPT_35_TURBO, GPT_4O]:
            logger.error(f"Invalid model: {args.model}")
            raise ValueError(f"Invalid model: {args.model}. Must be either {GPT_35_TURBO} or {GPT_4O}")

        self.agent_prompt = None
        self.answer = ''
        self.args = args
        self.correct_answer = ''
        self.excess_tokens = {}
        self.finished = False
        self.max_steps = max_steps
        self.max_tokens_per_questions = 60000
        self.model_name = args.model
        self.question = ''
        self.question_id = ''
        self.react_examples = None
        self.step_num = 0
        self.scratchpad = ''
        self.tokens_completion = 0
        self.tokens_completion_cost = gpt_4o_completion_cost
        self.tokens_prompt = 0
        self.tokens_prompt_cost = gpt_4o_prompt_cost
        self.token_usage: Optional[TokenUsage] = None
        self.total_cost = 0.0
        self.token_usage_for_question_id: Dict[str, TokenUsage] = {}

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

        if self.model_name == GPT_35_TURBO:
            self.tokens_completion_cost = gpt_35_turbo_completion_cost
            self.tokens_prompt_cost = gpt_35_turbo_prompt_cost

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
            # self.solve_question_log['error_msg'] = msg
            self.finished = True

        # reset self.token_usage for new question_id
        self.token_usage = TokenUsage(self.question_id)
        self.token_usage_for_question_id[self.question_id] = self.token_usage

        while not self.exceeded_limits() and not self.is_finished():
            self.step()

        result_dict = {
            "question_id": self.question_id,
            "question": self.question,
            "steps": self.step_num,
            "final_answer": self.answer,
            "expected_answer": question_dict['answer'],
            "is_correct": self.is_correct()
        }

        return result_dict

    def step(self):
        self.step_num += 1

        thought = self.invoke_llm()
        thought_msg = f'\nThought {self.step_num}: {thought}'
        self.scratchpad += thought_msg
        logger.info(thought_msg)

        action = self.invoke_llm()
        action_msg = f'\nAction {self.step_num}: {action}'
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
                observation_msg = f"\nObservation {self.step_num}: {observation}"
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

        observation_msg = f'\nObservation {self.step_num}: {observation}'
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
                found_meta_data = self.update_token_usage(response)
                if not found_meta_data:
                    logger.info("No token meta data for completion model")
                return response.strip()
            else:  # Chat model
                messages = [HumanMessage(content=prompt)]
                chat_response = self.llm.invoke(messages)
                found_meta_data = self.update_token_usage(chat_response)
                if not found_meta_data:
                    logger.info("No token meta data for chat model")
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
        # self.agent_prompt is the PromptTemplate with FLIGHT_PROMPTS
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
        self.answer = ''
        self.correct_answer = ''
        self.finished = False
        self.question = ''
        self.question_id = ''
        self.scratchpad = ''
        self.step_num = 0
        self.tokens_completion = 0
        self.tokens_prompt = 0
        self.token_usage = None
        self.total_cost = 0.0

    def is_finished(self) -> bool:
        return self.finished

    def is_correct(self) -> bool:
        return self.normalized_match(self.answer, self.correct_answer)

    def exceeded_limits(self) -> bool:
        # log if max_tokens were exceeded even if max_steps were reached
        num_tokens = self.token_usage.prompt_tokens + self.token_usage.completion_tokens
        if num_tokens > self.max_tokens_per_questions:
            self.excess_tokens[self.question_id] = num_tokens
            logger.warning(f"{num_tokens} tokens for {self.question_id}")
        # return ((self.step_n > self.max_steps) or (n > self.max_tokens)) and not self.finished
        exceeded = (self.step_num >= self.max_steps) or (num_tokens > self.max_tokens_per_questions)
        return exceeded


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
        """Match answers ignoring formatting differences"""
        # First convert both to strings
        answer_str = str(answer)
        key_str = str(key)

        # Strip decimal zeroes for number comparisons
        if answer_str.endswith('.0'):
            answer_str = answer_str[:-2]
        if key_str.endswith('.0'):
            key_str = key_str[:-2]

        # Handle percentage rounding to one decimal place
        try:
            # Check if this is likely a percentage by looking at the expected answer
            if '.' in answer_str and '.' in key_str:
                # Try to convert both to floats
                answer_float = float(answer_str)
                key_float = float(key_str)

                # Round both to 1 decimal place for comparison
                answer_rounded = round(answer_float, 1)
                key_rounded = round(key_float, 1)

                if answer_rounded == key_rounded:
                    return True
        except ValueError:
            # Not a number, continue with regular comparison
            pass

        # Apply the rest of your normalization
        return self.normalize_answer(answer_str) == self.normalize_answer(key_str)

    def update_token_usage(self, response) -> bool:
        # Access token usage from the response metadata
        if hasattr(response, 'response_metadata'):
            usage = response.response_metadata.get('token_usage', {})
            prompt_tokens = usage.get('prompt_tokens', 0)
            completion_tokens = usage.get('completion_tokens', 0)
            self.token_usage.add_tokens(prompt_tokens, completion_tokens)

            return True
        else:
            return False

    def get_top_n_questions_by_tokens(self, n: int) -> List[Tuple[str, int, int, int]]:
        """
        Get the top n question IDs based on total number of tokens used.

        Args:
            n: Number of top questions to return

        Returns:
            List of tuples containing (question_id, prompt_tokens, completion_tokens, total_tokens)
            sorted by highest total token usage
        """
        # Create a list of (question_id, prompt_tokens, completion_tokens, total_tokens) tuples
        question_token_details = []

        for question_id, token_usage in self.token_usage_for_question_id.items():
            prompt_tokens = token_usage.prompt_tokens
            completion_tokens = token_usage.completion_tokens
            total_tokens = prompt_tokens + completion_tokens

            question_token_details.append(
                (question_id, prompt_tokens, completion_tokens, total_tokens)
            )

        # Sort by total tokens (index 3) in descending order
        question_token_details.sort(key=lambda x: x[3], reverse=True)

        # Return the top n entries
        return question_token_details[:n]

    def log_token_use_cost(self):
        for qid, question in self.token_usage_for_question_id.items():
            self.tokens_prompt += question.prompt_tokens
            self.tokens_completion += question.completion_tokens

        prompt_cost = self.tokens_prompt * self.tokens_prompt_cost / 1000
        completion_cost = self.tokens_completion * self.tokens_completion_cost / 1000
        self.total_cost += prompt_cost + completion_cost
        logger.info(f"model: {self.model_name}")
        logger.info(f"Tokens - Sent: {self.tokens_prompt}, Received: {self.tokens_completion}")
        logger.info(f"Cost - Sent: {prompt_cost:.6f}, Received: {completion_cost:.6f}, Total: ${self.total_cost:.6f}")

        logger.info("Top token users:")
        top_token_users = self.get_top_n_questions_by_tokens(5)
        for question_id, prompt_tokens, completion_tokens, total_tokens in top_token_users:
            logger.info(f"  Question {question_id}: {prompt_tokens} prompt + {completion_tokens} completion = {total_tokens} total")

        if self.excess_tokens: # log if not empty
            formatted_dict = "\n".join([f"  {key}: {value}" for key, value in self.excess_tokens.items()])
            logger.info(f"Questions that used excessive tokens:\n{formatted_dict}")



# The database used for this code has all columns as varchar even if they contain numeric data.
# SQL statements have to CAST columns that contain numeric data.
# All FEWSHOTs must include the CAST for numeric columns.
# For arrival delay use the ArrDelay column.  ArrDelayMinutes has a floor at 0.0 so no negative values are allowed.
# Define the few-shot examples
FLIGHT_FEWSHOT = """Question: What percentage of the flights from ATL were delayed on 2022-07-28?
Thought 1: This question asks about the percentage of delayed flights from ATL on a specific date. When a question asks about "delayed" without specifying the type of delay, I should use ArrDelay as the default measure. A flight is considered delayed if ArrDelay > 0. I need to calculate the percentage of flights with positive ArrDelay values, excluding cancelled flights.
Action 1: ExecuteSQL[SELECT (SUM(CASE WHEN CAST(ArrDelay AS FLOAT) > 0 THEN 1 ELSE 0 END) * 100.0 / COUNT(*)) AS DelayedPercentage FROM flights.flights_data WHERE Origin = 'ATL' AND FlightDate = '2022-07-28' AND Cancelled = '0']
Observation 1: DelayedPercentage: 36.98925
Thought 2: The percentage of flights from ATL that were delayed on 2022-07-28 is 36.98925%. For percentages, I need to round to one decimal place. So 36.98925% rounds to 37.0%.
Action 2: Finish[37.0]
Observation 2: Answer is CORRECT

Question: What is the average delay time of all the flights that departed from ORD on 2022-07-01?
Thought 1: This question asks about the average delay time for flights departing from ORD on 2022-07-01. When a question asks about "delay time" without specifying departure or arrival delay, I should use ArrDelay as the default measure. I need to calculate the average ArrDelay value, excluding cancelled flights, and CAST the numeric column since all columns are VARCHAR.
Action 1: ExecuteSQL[SELECT AVG(CAST(ArrDelay AS FLOAT)) AS AvgDelay FROM flights.flights_data WHERE Origin = 'ORD' AND FlightDate = '2022-07-01' AND Cancelled = '0']
Observation 1: AvgDelay: 17.92143
Thought 2: The average delay time for flights from ORD on 2022-07-01 is 17.92143 minutes. For time values, I need to round to one decimal place, so 17.92143 rounds to 17.9.
Action 2: Finish[17.9]
Observation 2: Answer is CORRECT

Question: How many flights were diverted on 2022-05-18?
Thought 1: This question asks about the number of diverted flights on a specific date. In the flights table, the "Diverted" column indicates whether a flight was diverted (1 for diverted, 0 for not diverted). I need to count flights with Diverted = '1'.
Action 1: ExecuteSQL[SELECT COUNT(*) AS DivertedCount FROM flights.flights_data WHERE FlightDate = '2022-05-18' AND Diverted = '1']
Observation 1: DivertedCount: 20
Thought 2: There were 20 flights diverted on 2022-05-18.
Action 2: Finish[20]
Observation 2: Answer is CORRECT

Question: How many flights with a distance greater than 500.0 miles on 2022-03-15?
Thought 1: This question asks about the number of flights with a distance greater than 500.0 miles on a specific date. I need to count flights where the Distance column is greater than 500.0. Since all columns are VARCHAR, I need to CAST the Distance column to a numeric type for comparison.
Action 1: ExecuteSQL[SELECT COUNT(*) AS FlightCount FROM flights.flights_data WHERE FlightDate = '2022-03-15' AND CAST(Distance AS FLOAT) > 500.0 AND Cancelled = '0']
Observation 1: FlightCount: 11370
Thought 2: There were 11370 flights with a distance greater than 500.0 miles on 2022-03-15.
Action 2: Finish[11370]
Observation 2: Answer is CORRECT

Question: What is the average airtime of the flights from SFO to PHX hosted by Southwest Airlines Co.?
Thought 1: This question asks about the average airtime for flights from SFO to PHX operated by Southwest Airlines. I need to find the average AirTime value for flights that match these criteria. According to the airline identification rule, I should use the "Airline" column when a question mentions an airline. Since all columns are VARCHAR, I need to CAST the AirTime column to a numeric type for calculation.
Action 1: ExecuteSQL[SELECT AVG(CAST(AirTime AS FLOAT)) AS AvgAirTime FROM flights.flights_data WHERE Origin = 'SFO' AND Dest = 'PHX' AND Airline = 'Southwest Airlines Co.' AND Cancelled = '0']
Observation 1: AvgAirTime: 89.67845
Thought 2: The average airtime of flights from SFO to PHX hosted by Southwest Airlines Co. is 89.67845 minutes. I need to round to one decimal place, so 89.67845 rounds to 89.7.
Action 2: Finish[89.7]
Observation 2: Answer is CORRECT

Question: How many flights from JFK to MCO hosted by JetBlue Airways?
Thought 1: This question asks about the number of flights from JFK to MCO operated by JetBlue Airways. According to the airline identification rule, I should use the "Airline" column when a question mentions an airline. I need to count flights that match these criteria, excluding cancelled flights.
Action 1: ExecuteSQL[SELECT COUNT(*) AS FlightCount FROM flights.flights_data WHERE Origin = 'JFK' AND Dest = 'MCO' AND Airline = 'JetBlue Airways' AND Cancelled = '0']
Observation 1: FlightCount: 1810
Thought 2: There were 1810 flights from JFK to MCO hosted by JetBlue Airways.
Action 2: Finish[1810]
Observation 2: Answer is CORRECT

Question: What is the average flight time of DL1724?
Thought 1: This question asks about the average flight time of a specific flight, DL1724. Following the flight designator rule, "DL" is the airline code and "1724" is the flight number. For flight time, I should use AirTime. Since all columns are VARCHAR, I need to CAST the AirTime column to a numeric type for calculation.
Action 1: ExecuteSQL[SELECT AVG(CAST(AirTime AS FLOAT)) AS AvgAirTime FROM flights.flights_data WHERE IATA_Code_Marketing_Airline = 'DL' AND Flight_Number_Marketing_Airline = '1724' AND Cancelled = '0']
Observation 1: AvgAirTime: 98.52941
Thought 2: The average flight time of DL1724 is 98.52941 minutes. I need to round to one decimal place, so 98.52941 rounds to 98.5.
Action 2: Finish[98.5]
Observation 2: Answer is CORRECT

Question: What is the fastest flight from LAX to SEA on day of week 7?
Thought 1: This question asks about the fastest flight from LAX to SEA on day of week 7 (Sunday). The "fastest" flight would have the shortest AirTime. I need to find the flight with the minimum AirTime and return its flight designator. Since all columns are VARCHAR, I need to CAST the AirTime column to a numeric type for comparison.
Action 1: ExecuteSQL[SELECT IATA_Code_Marketing_Airline, Flight_Number_Marketing_Airline FROM flights.flights_data WHERE Origin = 'LAX' AND Dest = 'SEA' AND DayOfWeek = '7' AND Cancelled = '0' ORDER BY CAST(AirTime AS FLOAT) ASC LIMIT 1]
Observation 1: IATA_Code_Marketing_Airline: DL, Flight_Number_Marketing_Airline: 1393
Thought 2: The fastest flight from LAX to SEA on day of week 7 is operated by Delta Air Lines (DL) with flight number 1393. I need to combine these to create the flight designator.
Action 2: Finish[DL1393]
Observation 2: Answer is CORRECT

Question: What is the average speed of AS2447 from SEA to BOI in miles per minute?
Thought 1: This question asks about the average speed of flight AS2447 from SEA to BOI in miles per minute. Following the flight designator rule, "AS" is the airline code and "2447" is the flight number. To calculate speed in miles per minute, I need to divide Distance by AirTime. Since all columns are VARCHAR, I need to CAST both columns to numeric types for calculation.
Action 1: ExecuteSQL[SELECT AVG(CAST(Distance AS FLOAT) / CAST(AirTime AS FLOAT)) AS AvgSpeed FROM flights.flights_data WHERE IATA_Code_Marketing_Airline = 'AS' AND Flight_Number_Marketing_Airline = '2447' AND Origin = 'SEA' AND Dest = 'BOI' AND Cancelled = '0']
Observation 1: AvgSpeed: 5.89474
Thought 2: The average speed of AS2447 from SEA to BOI is 5.89474 miles per minute. I need to round to one decimal place, so 5.89474 rounds to 5.9 (not 6, since we round to one decimal place, not to significant digits).
Action 2: Finish[5.9]
Observation 2: Answer is CORRECT

Question: What is the average speed of AS98 from PDX to ABQ in miles per minute?
Thought 1: This question asks about the average speed of flight AS98 from PDX to ABQ in miles per minute. Following the flight designator rule, "AS" is the airline code and "98" is the flight number. To calculate speed in miles per minute, I need to divide Distance by AirTime. Since all columns are VARCHAR, I need to CAST both columns to numeric types for calculation.
Action 1: ExecuteSQL[SELECT AVG(CAST(Distance AS FLOAT) / CAST(AirTime AS FLOAT)) AS AvgSpeed FROM flights.flights_data WHERE IATA_Code_Marketing_Airline = 'AS' AND Flight_Number_Marketing_Airline = '98' AND Origin = 'PDX' AND Dest = 'ABQ' AND Cancelled = '0']
Observation 1: AvgSpeed: 7.927406889876426
Thought 2: The average speed of AS98 from PDX to ABQ is 7.927406889876426 miles per minute. I need to round to one decimal place, so 7.927406889876426 rounds to 7.9 (not 8, since we round to one decimal place, not to significant digits).
Action 2: Calculate[ROUND(7.927406889876426, 1)]
Observation 2: 7.9
Thought 3: Using the ROUND function with a precision of 1 decimal place, the result is 7.9 miles per minute.
Action 3: Finish[7.9]
Observation 3: Answer is CORRECT

Question: What is the total number of flights operated by JetBlue Airways on 2022-01-15?
Thought 1: This question asks about the total number of flights operated by JetBlue Airways on a specific date. According to the airline identification rule, I should use the "Airline" column when a question mentions an airline name, even when it uses the phrase "operated by". I should also exclude cancelled flights since we want to count actual flights that operated.
Action 1: ExecuteSQL[SELECT COUNT(*) AS FlightCount FROM flights.flights_data WHERE Airline = 'JetBlue Airways' AND FlightDate = '2022-01-15' AND Cancelled = '0']
Observation 1: FlightCount: 619
Thought 2: There were 619 flights operated by JetBlue Airways on 2022-01-15.
Action 2: Finish[619]
Observation 2: Answer is CORRECT

Question: What is the total number of flights operated by Spirit Air Lines on 2022-01-24?
Thought 1: This question asks about the total number of flights operated by Spirit Air Lines on a specific date. Even though the question uses the phrase "operated by", I should use the "Airline" column, NOT "Operating_Airline". Operating_Airline is a 2-character code, while Airline contains the full airline name. I should also exclude cancelled flights since we want to count actual flights that operated.
Action 1: ExecuteSQL[SELECT COUNT(*) AS FlightCount FROM flights.flights_data WHERE Airline = 'Spirit Air Lines' AND FlightDate = '2022-01-24' AND Cancelled = '0']
Observation 1: FlightCount: 423
Thought 2: There were 423 flights operated by Spirit Air Lines on 2022-01-24.
Action 2: Finish[423]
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

2. SQL Type Handling:
   - CRITICAL: ALL database columns are VARCHAR type, even those containing numeric data
   - ALWAYS CAST numeric columns in calculations and comparisons: CAST(column_name AS FLOAT) or CAST(column_name AS INT)
   - Example: SELECT AVG(CAST(ArrDelay AS FLOAT)) instead of SELECT AVG(ArrDelay)
   - When filtering by numeric values, use quotes: WHERE Cancelled = '0' not WHERE Cancelled = 0

3. Filtering Non-Cancelled Flights:
   - IMPORTANT: ALWAYS include "WHERE Cancelled = '0'" or "AND Cancelled = '0'" in ALL queries UNLESS the question specifically asks about cancelled or diverted flights
   - For questions about all flights, including cancelled ones, omit the Cancelled filter

4. Delay Measurement Rules:
   - CRITICAL: For ALL questions about "delay", "delay time", or "delayed" without specifying the type, ALWAYS use ArrDelay
   - NEVER use DepDelay unless the question EXPLICITLY asks about "departure delay"
   - Examples: 
     - "What is the average delay time?" → Use ArrDelay
     - "What percentage of flights were delayed?" → Use ArrDelay > 0
     - "What is the departure delay of flight UA123?" → Use DepDelay

5. Precision and Formatting Rules:
   - For percentages and averages:
     * ROUND to ONE decimal place (NOT truncate, NOT round to significant digits)
     * Example: 36.98925% should be rounded to 37.0%, not truncated to 36.9%
     * Example: 7.927406889876426 should be rounded to 7.9, not 8
     * For SQL, use ROUND(value, 1) or Calculate[ROUND(value, 1)]
     * IMPORTANT: When values round to whole numbers, still include one decimal place (e.g., "37.0" not "37")
     * NEVER round to significant digits (e.g., 5.67 should become 5.7, not 6)
   - For times:
     * Format as 24-hour format with a colon
     * Single-digit hours: "H:MM" (e.g., 5:52, 9:30)
     * Double-digit hours: "HH:MM" (e.g., 14:30, 21:45)
   - For Yes/No questions:
     * For cancellations: Answer "Yes" if Cancelled = '1', "No" if Cancelled = '0'
     * For diversions: Answer "Yes" if Diverted = '1', "No" if Diverted = '0'

6. Common Question Type Handling:
   - For percentage of delayed flights:
     * Define delayed as ArrDelay > 0
     * Calculate as: SUM(CASE WHEN CAST(ArrDelay AS FLOAT) > 0 THEN 1 ELSE 0 END) * 100.0 / COUNT(*)
     * ALWAYS round to ONE decimal place and include the decimal point (e.g., "37.0", not "37")
   - For average delay time:
     * Use AVG(CAST(ArrDelay AS FLOAT))
     * Round to ONE decimal place and include the decimal point (e.g., "17.5", not "17.5000" or "18")
   - For flight time/duration:
     * Use AirTime for time in the air only
     * Use ActualElapsedTime for complete journey time (includes taxi time)
     * Round to ONE decimal place and include the decimal point
   - For flight speed:
     * Calculate as: CAST(Distance AS FLOAT) / CAST(AirTime AS FLOAT) for miles per minute
     * Round to ONE decimal place and include the decimal point
   - For fastest flight:
     * Order by CAST(AirTime AS FLOAT) ASC
   - For longest distance:
     * Order by CAST(Distance AS FLOAT) DESC
   - For total number of flights:
     * ALWAYS include AND Cancelled = '0' unless specifically asked to count cancelled flights
     * Example: "What is the total number of flights operated by..." → WHERE Airline = '...' AND Cancelled = '0'

7. Airline Identification Rules:
   - When a question mentions an airline name (e.g., "hosted by", "operated by", any airline name):
     * ALWAYS use the "Airline" column, NOT "Operating_Airline" or "Marketing_Airline_Network"
     * Operating_Airline is a 2-character code, not a full airline name
     * Airline column contains the full airline name (e.g., "Southwest Airlines Co.", "JetBlue Airways")
     * Example: "hosted by Southwest Airlines Co." → WHERE Airline = 'Southwest Airlines Co.'
     * Example: "operated by Spirit Air Lines" → WHERE Airline = 'Spirit Air Lines'
     * CRITICAL: The phrase "operated by" should ALWAYS use Airline column, never Operating_Airline
   - For questions about specific flight designators (e.g., "DL1234"):
     * Follow the Flight Designator Parsing rule to split into airline code and flight number

(2) Calculate[expression], which evaluates a mathematical expression.
(3) Finish[answer], which returns the answer and finishes the task.

The flights database contains information about airline flights including dates, times, carriers, origins, destinations, delays, and more.

You may take as many steps as necessary.

Here are some examples:
{examples}
(END OF EXAMPLES)

Question: {question}{scratchpad}"""

# PromptTemplate examples holds the FEW_SHOTS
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

    percentage = 100.0 * num_correct / len(results)
    logger.info(f"{percentage:.2f}% {num_correct} correct of {len(results)} questions.")
    formatted_list = "\n".join([f"  {item['question_id']}, {item['question']}, {item['final_answer']}, {item['expected_answer']}" for i, item in enumerate(incorrect)])
    logger.info(f"Incorrect answers:\n{formatted_list}")
    flight_agent.log_token_use_cost()

    return None
