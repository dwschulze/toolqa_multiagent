import json
import logging
import os
import re
import string
from datetime import datetime

import pandas as pd
import tiktoken
from langchain.prompts import PromptTemplate
from langchain.schema import HumanMessage
from langchain_openai import OpenAI

import data_utils
import toolqa_agent_utils
from flight.flight_fewshot import FLIGHT_EASY
from flight.flight_prompts import flight_react_agent_prompt

logger = logging.getLogger(__name__)

def solve_questions(questions, args):
    logger.info("flight_agent")
    logger.info(f"{len(questions)} questions")
    logger.info(questions)

    flight_agent = FlightReActAgent(args)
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

    return None


class FlightReActAgent:
    def __init__(self,
                 args,
                 max_steps: int = 20,
                 agent_prompt: PromptTemplate = flight_react_agent_prompt,
                 ) -> None:
        self.args = args
        self.question = ''
        self.question_id = ''
        self.answer = ''
        self.correct_answer = ''
        self.max_steps = max_steps
        self.agent_prompt = agent_prompt
        self.model_name = args.model
        self.step_n = 0
        self.finished = False
        self.scratchpad = ''
        self.solve_question_log = {}
        self.data_tools_class = data_utils.DataToolsForCsv()

        if self.model_name.endswith("-instruct"):
            # For instruct/completion models
            # from langchain_openai import OpenAI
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

        self.react_examples = FLIGHT_EASY
        # if args.prompt == "easy":
        #     self.react_examples = FLIGHT_EASY
        # else:
        #     self.react_examples = FLIGHT_EASY   #  TODO add FLIGHT_HARD flight_fewshot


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

        while not self.is_halted() and not self.is_finished():
            self.step()

        self._save_solve_question_log()

        result_dict = {
            "question_id": self.question_id,
            "question": self.question,
            "steps": self.step_n, #len(self.conversation_logs[conversation_id]["steps"]),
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
            # action_type, argument = parse_action(action)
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
            elif action_type == 'LoadDB':
                observation = self.data_tools_class.db_loader(target_db="flights")
            elif action_type == 'FilterDB':
                try:
                    observation = self.data_tools_class.data_filter(argument)
                except Exception as e:
                    msg = f'data_filter failed for argument {argument}: {e}'
                    logger.error(msg)
                    observation = msg
            elif action_type == 'GetValue':
                try:
                    observation = self.data_tools_class.get_value(argument)
                except Exception as e:
                    msg = f'get_value failed for argument {argument}: {e}'
                    logger.error(msg)
                    observation = msg
            else:
                msg = f'Invalid Action {action_type}'
                observation = msg
                logger.error(msg)

        observation_msg = f'\nObservation {self.step_n}: {observation}'
        self.scratchpad += observation_msg
        logger.info(observation_msg)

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
        return ((self.step_n > self.max_steps) or (len(self.enc.encode(self.get_updated_agent_prompt())) > 3896)) and not self.finished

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
