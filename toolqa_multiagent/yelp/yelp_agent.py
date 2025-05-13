import os
import json
import time
# import logging
# import sys
from datetime import datetime
import openai
# import argparse
import uuid
import re
import string
from typing import List, Dict, Any, Tuple, Optional, Union
import mysql.connector as msql
import wolframalpha

import data_utils


# Tools implementation

def WolframAlphaCalculator(input_query: str) -> str:
    """
    Returns the calculation result from Wolfram Alpha 
    """
    try:
        wolfram_alpha_appid = os.getenv("WOLFRAMALPHA_API_KEY")
        wolfram_client = wolframalpha.Client(wolfram_alpha_appid)
        res = wolfram_client.query(input_query)
        assumption = next(res.pods).text
        answer = next(res.results).text
        # return f"Assumption: {assumption} \nAnswer: {answer}"
    except Exception as e:
        answer = "not able to calculate an answer"
    return answer

def execute_python(python_code: str) -> str:
    """
    Returns the result of python code.
    """
    global_var = {"ans": 0}
    try:
        exec(python_code, global_var)
        # print(str(global_var))
    except Exception as e:
        return str(e)
    return str(global_var['ans'])

# yelp agent
class YelpReActAgent:
    """ReAct Agent implementation for the Yelp dataset."""

    def __init__(self, logger: Any, model: str = "gpt-4o", max_steps: int = 10):
        """
        Initialize the ReAct agent.

        Args:
            model: The OpenAI model to use
            max_steps: Maximum number of reasoning steps
        """
        self.model = model
        self.max_steps = max_steps
        self.client = openai.OpenAI(
            api_key=os.getenv("OPENAI_API_KEY")
            )
        self.logger = logger
        self.conversation_logs = {}
        self.current_conversation_id = None # Added to store current conv ID

    def execute_tool(self, action_string: str) -> Tuple:
        """Executes a tool from the action string."""
        self.logger.info(f"Executing action: {action_string}")

        pattern = r'^\s*(\w+)\[(.*?)\]\s*$'
        match = re.match(pattern, action_string.strip(), re.DOTALL | re.IGNORECASE)
        if not match:
            error_msg = "Invalid action format. Use ToolName[arguments]."
            return None, error_msg

        action_type = match.group(1)
        argument = match.group(2)
        # self.logger.info(f"[TOOL]: {action_type}")
        # self.logger.info(f"[Argument]: {argument}")

        if action_type == "Calculate":
            result = WolframAlphaCalculator(argument)
            self.logger.info(f"[TOOL] Calculate result: {result}")
            return action_type, result
        elif action_type == "PythonInterpreter":
            result = execute_python(argument)
            self.logger.info(f"[TOOL] PythonInterpreter result: {result}")
            return action_type, result
        elif action_type == "SearchDB":
            retrieval_result = data_utils.execute_sql(argument)

            # Log the DB search result
            self.logger.info(f"SQL RESULT:\n{''.join(['-' for _ in range(50)])}\n{retrieval_result}\n{''.join(['-' for _ in range(50)])}")

            return action_type, retrieval_result
        elif action_type == "Finish":
            self.logger.info(f"[TOOL] Final answer: {argument}")
            # return f"Final answer submitted: {argument}"
            return action_type, argument
        else:
            error_msg = f"Unknown action: {action_type}. Valid actions are Calculate[formula], SearchDB[sql_statement], and Finish[answer]."
            self.logger.error(f"[TOOL] Error: {error_msg}")
            return action_type, error_msg

    def get_system_prompt(self) -> str:
        """
        Return the system prompt for the agent, including best-practice guidelines and an example of tool usage.
        """
        # Step-by-step best-practice guidelines
        guidelines = """\
--------------------------------------------------
<SYSTEM_PROMPT>

You are a tool-using AI agent that answers questions about businesses with Yelp data using Thought, Action, and Observation steps.

Your job is to answer questions like:
- "What is the address of Snip Philadelphia in area with postal code 19130?"
- "Is Melodies Cafe still open in area with postal code 19003, Ardmore, PA?"
- "How many Wholesale Stores businesses are there in Boise, ID?"

You must follow the exact protocol and output format described below. Accuracy is critical.

--------------------------------------------------
<GUIDELINES>

🔹 HOW TO ANSWER QUESTIONS

1. You have access to a MySQL database yelp and table yelp_data to answer the questions. The schema of the table is:
   - business_id: id of the business
   - name: name of the business
   - address: address of the business
   - city: city where the business is located
   - state: 2-letter state where the business is located, such as CA
   - postal_code: postal code of the business
   - latitude: latitude of the coordinates
   - longitude: longitude of the coordinates
   - stars: star rating of the business such as 4.3
   - review_count: how many reviews the business has received
   - is_open: if the business is open. 0 means No, 1 means Yes
   - attributes: attribute of the business, such as whether it is by appointment only
   - categories: categories the business is in. could be multiple categoies like "Shipping Centers, Printing Services"
   - hours: hours of operation.

2. Use the tool: SearchDB[sql_statement]

   - All information must be passed inside a **single unquoted string**, e.g.:
     ✅ SearchDB[select count(*) from yelp.yelp_data where categories like '%Printing Services%' and city='Boise']

   - Write proper sql statement based on the question and the table schema.

3. All fields in yelp.yelp_data table are varchar. If you need calculations based on stars, review_count, latitude and longitude when retrieving data, you need to cast properly first.

4. If you need to do additional calculations after you retrive the data from the database table, you can use:
   - Calculate[formula], which calculates the formula and returns the result.
   - PythonInterpreter[code], which interprets the Python code and returns the result. 
   
5. Read the Observation output and find the **precise** value that answers the question. Don't give extra information.

6. Output the answer using:
   Action N: Finish[ANSWER]

   🔹 Format rules for answers:
   - is_open: No for 0; Yes for 1
   - hours: 'Monday': '8:30-18:0', 'Tuesday': '8:30-18:0', 'Wednesday': '8:30-18:0', 'Thursday': '8:30-18:0', 'Friday': '8:30-18:0', 'Saturday': '9:0-16:0'
   - star rating: float number
   - review count: integer

7. If you need to write python code, make sure to use "ans" as the return variable.

8. Only answer from retrieved content.

9. If the attributes the question is asking about is not in the data, you can assume the answer is No.

10. For calculating averages such as average review counts or average star ratings, keep the result with two decimal points, i.e. 2.80 -> 2.8; 1.343 -> 1.34.

11. If the question is asking about something within certain mile radius of an address or a business, you should query lat and lon from the database using the name or address, then use the lat, lon and Haversine formula in sql to find the result.

12. If the calculations can be done in the database with sql statement, you should do that instead of using other tools.

13. If you need to use PythonInterpreter, DO NOT put quotes around the code.

14. If the question is asking for a business, just respond with the business name. Do not offer extra info like address.

--------------------------------------------------
<EXAMPLES>

✅ GOOD ACTION FORMATS:

- SearchDB[SELECT stars FROM yelp.yelp_data where name='The UPS Store' and postal_code='63123']
- SearchDB[SELECT count(*) FROM yelp.yelp_data where is_open=1 and city='Affton']
- Calculate[mean(25, 12)]
- PythonInterpreter[from geopy.distance import geodesic\nloc1 = (41.49008, -71.312796)\nloc2 = (41.499498, -81.695391)\nans = geodesic(loc1, loc2).miles]

❌ BAD FORMATS:

- PythonInterpreter["import math\nans=math.sqrt(4)"] ← Wrong: quotes around string

--------------------------------------------------
<WORKFLOW FORMAT>

For each question, follow this structure:

Thought 1: (Explain your reasoning)
Action 1: SearchDB[sql_statement]
PAUSE
Observation 1: (System returns data)
Thought 2: (Refine reasoning based on Observation)
Action 2: SearchDB[alternate format or refined query]
PAUSE
Observation 2: ...
7. Action N: Finish[FINAL_ANSWER]

Important:
- NEVER hallucinate answers.
- ONLY return the exact required string (no explanation).

--------------------------------------------------
<FAILURE AVOIDANCE>

⚠️ IF you get `Invalid action format`, you used quotes incorrectly. Fix it.

⚠️ You will be evaluated by exact match. Errors = failure.

--------------------------------------------------
Available Tools:
(1) SearchDB[sql_statement]
(2) Calculate[formula]
(3) PythonInterpreter[code]
(4) Finish[ANSWER]

Your mission: Return the correct answer string using the exact format, or retry intelligently.

</SYSTEM_PROMPT>
--------------------------------------------------"""

        # Combine the guidelines and the base instructions
        return guidelines

    def solve_question(self, question: Dict[str, Any]) -> Dict[str, Any]:
        """Solve a question using the ReAct approach."""
        question_id = question["qid"]
        question_text = question["question"]
        expected_answer = question.get("answer", "")

        self.logger.info(f"Solving question {question_id}: {question_text}")

        # Build the final system prompt with guidelines
        system_prompt = self.get_system_prompt()
        # self.logger.info(f"Using system prompt:\n{system_prompt}")

        # Initialize conversation log
        conversation_id = str(uuid.uuid4())
        self.current_conversation_id = conversation_id # Store current ID
        self.conversation_logs[conversation_id] = {
            "question_id": question_id,
            "question": question_text,
            "expected_answer": expected_answer,
            "steps": [],
            "final_answer": None,
            "start_time": datetime.now().isoformat(),
            "end_time": None,
        }

        # Start the conversation with system + user
        messages = [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": question_text}
        ]

        scratchpad = ""
        current_step = 1
        final_answer = None
        terminated = False

        while current_step <= self.max_steps and not terminated:
            step_log = {
                "step_num": current_step,
                "messages": messages.copy(),
                "timestamp": datetime.now().isoformat()
            }

            # Ensure the user's last message includes the scratchpad (ReAct style iterative input)
            if len(messages) > 1 and messages[-2]["role"] == "user":
                messages[-2]["content"] = f"{question_text}{scratchpad}"

            try:
                start_time = time.time()
                response = self.client.chat.completions.create(
                    model=self.model,
                    messages=messages,
                    temperature=0.7,
                    max_tokens=1500
                )
                end_time = time.time()

                response_message = response.choices[0].message
                content = response_message.content
                content = content.replace("PAUSE","")
                step_log["response"] = response.model_dump()
                step_log["api_time"] = end_time - start_time

                self.logger.info(f"Model response: {content}")

                # Extract Thought and Action or Finish
                thought_match = re.search(
                    r'(?:Thought|thought)\s*\d*\s*:(.+?)(?=(?:Action|action|Finish|finish)\s*\d*\s*:|$)',
                    content, re.DOTALL | re.IGNORECASE
                )
                action_match = re.search(
                    r'(?:Action|action)\s*\d*\s*:(.+?)(?=(?:Observation|observation)\s*\d*\s*:|$)',
                    content, re.DOTALL | re.IGNORECASE
                )
                finish_match = re.search(
                    r'(?:Finish|finish)(?:\s*\d*\s*:)?\s*\[(.+?)\]',
                    content, re.DOTALL | re.IGNORECASE
                )

                if thought_match:
                    thought = thought_match.group(1).strip()
                    scratchpad += f"\nThought {current_step}: {thought}"
                    step_log["thought"] = thought

                    self.logger.info(f"Thought {current_step}: {thought}")

                    if action_match:
                        action = action_match.group(1).strip()
                        scratchpad += f"\nAction {current_step}: {action}"
                        step_log["action"] = action

                        self.logger.info(f"Action {current_step}: {action}")

                        action_type, execution_result = self.execute_tool(action)
                        if action_type != "Finish":
                            observation = execution_result
                            scratchpad += f"\nObservation {current_step}: {observation}"
                            step_log["observation"] = observation

                            self.logger.info(f"Observation {current_step}: {observation}")
                        else:
                            final_answer = execution_result
                            formatted_answer = format_answer(final_answer)
                            if formatted_answer != final_answer:
                                final_answer = formatted_answer
                            scratchpad += f"\nAction {current_step}: Finish[{final_answer}]"

                            step_log["action"] = f"Finish[{final_answer}]"

                            self.logger.info(f"Final Answer: {final_answer}")
                            terminated = True

                    elif finish_match:
                        final_answer = finish_match.group(1).strip()
                        formatted_answer = format_answer(final_answer)
                        if formatted_answer != final_answer:
                            final_answer = formatted_answer
                        scratchpad += f"\nAction {current_step}: Finish[{final_answer}]"

                        step_log["action"] = f"Finish[{final_answer}]"

                        self.logger.info(f"Final Answer: {final_answer}")
                        terminated = True
                    else:
                        # No action or finish found
                        self.logger.warning(f"No action or finish found in response: {content}")
                        step_log["error"] = "No action found in response"
                        self.logger.info("ERROR: No action or finish found in response")
                
                elif action_match:
                    action = action_match.group(1).strip()
                    action = action.replace('\n', ' ')
                    scratchpad += f"\nAction {current_step}: {action}"
                    step_log["action"] = action

                    self.logger.info(f"Action {current_step}: {action}")

                    action_type, execution_result = self.execute_tool(action)
                    if action_type != "Finish":
                        observation = execution_result
                        scratchpad += f"\nObservation {current_step}: {observation}"
                        step_log["observation"] = observation

                        self.logger.info(f"Observation {current_step}: {observation}")
                    else:
                        final_answer = execution_result
                        formatted_answer = format_answer(final_answer)
                        if formatted_answer != final_answer:
                            final_answer = formatted_answer
                        scratchpad += f"\nAction {current_step}: Finish[{final_answer}]"

                        step_log["action"] = f"Finish[{final_answer}]"

                        self.logger.info(f"Final Answer: {final_answer}")
                        terminated = True

                else:
                    # Check direct finish
                    if finish_match:
                        final_answer = finish_match.group(1).strip()
                        formatted_answer = format_answer(final_answer)
                        if formatted_answer != final_answer:
                            final_answer = formatted_answer

                        scratchpad += f"\nThought {current_step}: I have enough information."
                        scratchpad += f"\nAction {current_step}: Finish[{final_answer}]"

                        step_log["thought"] = "I have enough information."
                        step_log["action"] = f"Finish[{final_answer}]"

                        self.logger.info(f"Final Answer: {final_answer}")
                        terminated = True
                    else:
                        self.logger.warning(f"Response doesn't follow ReAct format: {content}")
                        step_log["error"] = "Response doesn't follow ReAct format"
                        self.logger.info("ERROR: Response doesn't follow ReAct format")

                messages.append({"role": "assistant", "content": content})
                messages.append({"role": "user", "content": f"{question_text}{scratchpad}"})

                self.conversation_logs[conversation_id]["steps"].append(step_log)
                current_step += 1

                if terminated:
                    break

            except Exception as e:
                self.logger.error(f"Error in step {current_step}: {str(e)}")
                step_log["error"] = str(e)
                self.conversation_logs[conversation_id]["steps"].append(step_log)
                self.logger.info(f"ERROR in step {current_step}: {str(e)}")
                break

        # If no final answer but ran out of steps, try to parse from last step
        if not final_answer and self.conversation_logs[conversation_id]["steps"]:
            last_step = self.conversation_logs[conversation_id]["steps"][-1]
            last_response = last_step.get("response", {})
            last_content = ""

            if isinstance(last_response, dict) and "choices" in last_response:
                choices = last_response.get("choices", [])
                if choices:
                    msg = choices[0].get("message", {})
                    if isinstance(msg, dict):
                        last_content = msg.get("content", "")

            fm = re.search(
                r'(?:Finish|finish)(?:\s*\d*\s*:)?\s*\[(.+?)\]',
                last_content, re.DOTALL | re.IGNORECASE
            )
            if fm:
                final_answer = fm.group(1).strip()
                self.logger.info(f"Extracted final answer from last step: {final_answer}")
                self.logger.info(f"Extracted final answer: {final_answer}")

        is_correct = False
        if final_answer:
            is_correct = exact_match(final_answer, expected_answer)
            if is_correct:
                self.logger.info(f"CORRECT: '{final_answer}' matches expected '{expected_answer}'")
                self.logger.info(f"RESULT:  CORRECT - '{final_answer}' matches '{expected_answer}'")
            else:
                self.logger.info(f"INCORRECT: '{final_answer}' vs expected '{expected_answer}'")
                self.logger.info(f"RESULT:  INCORRECT - '{final_answer}' vs '{expected_answer}'")

        self.conversation_logs[conversation_id]["final_answer"] = final_answer
        self.conversation_logs[conversation_id]["is_correct"] = is_correct
        self.conversation_logs[conversation_id]["end_time"] = datetime.now().isoformat()
        self._save_conversation_log(conversation_id)

        return {
            "question_id": question_id,
            "question": question_text,
            "steps": len(self.conversation_logs[conversation_id]["steps"]),
            "final_answer": final_answer,
            "expected_answer": expected_answer,
            "is_correct": is_correct
        }

    def _save_conversation_log(self, conversation_id: str):
        """Save the conversation log to a file."""
        os.makedirs("yelp_conversation_logs", exist_ok=True)
        log_path = os.path.join("yelp_conversation_logs", f"{conversation_id}.json")
        with open(log_path, "w", encoding="utf-8") as f:
            json.dump(self.conversation_logs[conversation_id], f, indent=2)
        self.logger.info(f"Yelp Conversation log saved to {log_path}")


def normalize_answer(s):
    """Normalize the answer for comparison."""
    def remove_articles(text):
        return re.sub(r"\b(a|an|the)\b", " ", text)

    def white_space_fix(text):
        return " ".join(text.split())

    def remove_punc(text):
        exclude = set(string.punctuation)
        return "".join(ch for ch in text if ch not in exclude)

    def lower(text):
        return text.lower()

    return white_space_fix(remove_articles(remove_punc(lower(s))))

def exact_match(answer, key) -> bool:
    """Check if the answer matches the key."""
    if isinstance(key, int) or isinstance(key, float):
        return normalize_answer(answer) == normalize_answer(str(key))
    return normalize_answer(answer) == normalize_answer(key)

def format_answer(answer):
    """Format the answer to match the expected format."""
    if "latitude" in answer and "longitude" in answer:
        matches = re.findall(r'-?\d+\.\d+', answer)
        answer = ", ".join(matches)

    # If we couldn't format it, return as is
    return answer