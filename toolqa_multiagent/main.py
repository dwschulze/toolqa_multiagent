"""
# meta-agent to work with specialized agents to answer ToolQA questions (Agenda, Flights and Yelp)
# =====================================================================================================
#
# PREREQUISITES:
# -------------
# 1. Install required dependencies in requirements.txt
#
# 2. Set the following environment variable in .env
#    - OPENAI_API_KEY
#    - WOLFALPHA_API_KEY
#    - DB_HOST
#    - DB_USER
#    - DB_PWD
#    - CHROMA_DB_PATH
#
# CONFIGURATION:
# -------------
#
#
# SAMPLE COMMANDS:
# --------------
# Basic usage:
#    python main.py
#
# Specify a different model:
#    python main.py --model gpt-4-turbo
#
# Use entity summarization:
#    python main.py --use-entity-summary
#
# Use custom question file(s):
#    python main.py --questions flight,easy,15,15 --questions agenda,hard,10,20 
#
# Save results to a specific file:
#    python main.py --output my_results.json
#
# Enable debug logging:
#    python main.py --debug
#
# Full example with multiple options:
#    python main.py --model gpt-4o --max-steps 15 --questions agenda,hard,10,20 --output medium_results.json --use-entity-summary
#
# Example with debug, entity summary, and custom path:
#    python main.py --model gpt-4o --max-steps 8 --use-entity-summary --questions agenda,hard,10,20 --output results.json --debug
#
# OUTPUT FILES:
# -----------
# - Results: [output].json (default: results.json)
# - Detailed logs: logs/toolqa_answers_[timestamp].log
# - Summary logs: logs/toolqa_answers_[timestamp].log
# - Conversation logs: conversation_logs/[conversation_id].json
#
"""
import os
import json
import jsonlines
import itertools
from collections import defaultdict
from pathlib import Path
import logging
from datetime import datetime
import argparse
from typing import List, Dict, Any, Tuple, Optional, Union
from meta import meta_agent
from agenda import agenda_agent
from flight import flight_agent
from yelp import yelp_agent
import time

# Configure logging
log_dir = "logs"
os.makedirs(log_dir, exist_ok=True)
timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
log_file = os.path.join(log_dir, f"toolqa_answers_{timestamp}.log")

# Create a second, more concise log file
summary_log_file = os.path.join(log_dir, f"toolqa_answers_summary_{timestamp}.log")

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    handlers=[
        logging.FileHandler(log_file),
        logging.StreamHandler()
    ]
)

logger = logging.getLogger(__name__)

# Create a separate logger for the summary log
summary_logger = logging.getLogger("summary")
summary_logger.setLevel(logging.INFO)
summary_handler = logging.FileHandler(summary_log_file)
summary_handler.setFormatter(logging.Formatter("%(message)s"))  # Simpler format without timestamps
summary_logger.addHandler(summary_handler)
# Prevent the summary logger from propagating to the root logger
summary_logger.propagate = False

def log_summary(message):
    """Helper function to log to the summary file."""
    summary_logger.info(message)

def parse_questions(arg):
    try:
        domain, hardness, start_index, num_questions = arg.split(',')
        return domain, hardness, int(start_index), int(num_questions)
    except (ValueError, TypeError):
        raise argparse.ArgumentTypeError("Questions must be domain, hardness, start index and number of questions")
    
def load_questions(questions_params):

    data_dir = Path(__file__).parent.parent.joinpath('data')
    questions = []
    for questions_param in questions_params:
        domain, hardness, start_index, num_questions = questions_param
        # question_file = data_dir + "/questions/" + hardness + "/" + domain + "-" + hardness + ".jsonl"
        questions_file = "{}/questions/{}/{}-{}.jsonl".format(data_dir, hardness, domain, hardness)
        with jsonlines.open(questions_file) as reader:
            line_iterator = reader
            if start_index > 0:
                line_iterator = itertools.islice(line_iterator, start_index, None)

            if num_questions is not None:
                line_iterator = itertools.islice(line_iterator, num_questions)

            for line_number, line in enumerate(line_iterator, start=start_index+1):
                try:
                    question = {
                        "qid": line.get("qid", f"q_{len(questions)}"),
                        "question": line.get("question", ""),
                        "answer": line.get("answer", "")
                    }
                    questions.append(question)
                except jsonlines.InvalidLineError as e:
                    print(f"Error on line {line_number}: {e}")
                    logger.error(f"Error on line {line_number}: {e}")
                except Exception as e:
                    print(f"Unexpected error on line {line_number}: {e}")
                    logger.error(f"Unexpected error on line {line_number}: {e}")

    return questions

# --questions is a tuple of the form domain,hardness,start_index,num_questions that is comma separated with no spaces.
# if questions arg is not provided it would default to agenda,easy,15,30
# python main.py --questions flight,easy,15,15 --questions agenda,hard,10,20
def main():
    parser = argparse.ArgumentParser(description="Run the multi-agent system on the Agenda, Flights and Yelp dataset from ToolQA")
    parser.add_argument("--model", type=str, default="gpt-4o", help="The OpenAI model to use")
    parser.add_argument("--max-steps", type=int, default=10, help="Maximum number of reasoning steps")
    parser.add_argument("--output", type=str, default="results.json", help="Output file for results")
    parser.add_argument("--debug", action="store_true", help="Enable debug logging")
    parser.add_argument("--use-entity-summary", action="store_true", help="Use entity summarization instead of raw retrieval data")
    parser.add_argument("--questions", type=parse_questions, default=None, action="append", help='Format: domain,hardness,start_index,num_questions (comma-separated, no spaces)')

    args = parser.parse_args()

    if args.debug:
        logger.setLevel(logging.DEBUG)
    
    questions_params = []
    if args.questions is None:
        questions_params.append(('agenda', 'easy', 15, 30))
    else:
        for domain, hardness, start_index, num_questions in args.questions:
            questions_params.append((domain, hardness, start_index, num_questions))
    
    # if len(questions_params) == 0:
    #     print("No question parameters provided")
    #     logger.error("No question parameters provided")
    #     exit(1)

    questions = load_questions(questions_params)
    logger.info(f"Loaded {len(questions)} questions")

    meta_agent_ = meta_agent.MetaAgent(
        logger=logger,
        model=args.model
    )

    if not(meta_agent_.using_chroma_db) or not (meta_agent_.flights_db) or not (meta_agent_.yelp_db):
        # print("Error: No knowledge base detected for question answering")
        logger.error("Error: No knowledge base detected for question answering")
        exit(1)
    else:
        logger.info("meta agent initialized with necessary knowledge base")

    # Log run configuration and settings in the summary file
    log_summary(f"\n{''.join(['=' for _ in range(50)])}")
    log_summary(f"RUN CONFIGURATION ({datetime.now().strftime('%Y-%m-%d %H:%M:%S')})")
    log_summary(f"{''.join(['=' for _ in range(50)])}")
    log_summary(f"Model: {args.model}")
    log_summary(f"Max steps for ReAct: {args.max_steps}")
    log_summary(f"Entity summarization: {'ENABLED' if args.use_entity_summary else 'DISABLED'}")
    log_summary(f"Chroma DB Path: {meta_agent_.chroma_db_path}")

    if args.use_entity_summary:
        log_summary(f"\nENTITY SUMMARIZATION MODE: Raw retrieval data will be replaced with structured entity summaries")
    else:
        log_summary(f"\nSTANDARD RETRIEVAL MODE: Using raw agenda data directly without entity extraction")
    log_summary(f"{''.join(['=' for _ in range(50)])}\n")

    log_summary(f"Running evaluation on {len(questions)} questions\n")

    results = []
    assessment = defaultdict(lambda : defaultdict(lambda: defaultdict(int)))
    
    agenda_agent_ = None
    flight_agent_ = None
    yelp_agent_ = None

    for i, question in enumerate(questions):
        # print(f"\n[{i+1}/{len(questions)}] Processing: {question['question']}")
        logger.info(f"\n[{i+1}/{len(questions)}] Processing: {question['question']}")
        try:
            specialized_agent = meta_agent_(question['question'])
            time.sleep(1)
            if not(specialized_agent):
                logger.error("Error: not able to find specialized agent to answer the question. Skipping")
                results.append({
                    "question_id": question.get("qid", "unknown"),
                    "question": question.get("question", ""),
                    "agent": "no agent",
                    "final_answer": None,
                    "expected_answer": question['answer'],
                    "is_correct": False,
                    "error": "no agent"
                    })
                continue
        except Exception as e:
            logger.error(f"Error processing question {question.get('qid', 'unknown')}: {str(e)}")
            print(f"ERROR: {str(e)}")
            results.append({
                "question_id": question.get("qid", "unknown"),
                "question": question.get("question", ""),
                "agent": "no agent",
                "final_answer": None,
                "expected_answer": question['answer'],
                "is_correct": False,
                "error": str(e)
            })
            continue
        try:   
            if specialized_agent == "Agenda":
                logger.info("invoking Agenda agent to answer the question")
                if not(agenda_agent_):
                    # initialize agenda_agent and solve the current question
                    agenda_agent_ = agenda_agent.AgendaReActAgent(
                        model=args.model,
                        max_steps=args.max_steps,
                        use_entity_summary=args.use_entity_summary,
                        logger =logger
                        )
                    result = agenda_agent_.solve_question(question)
                    # expect result to be a dict with keys at least "is_correct", "final_answer"
                else:
                    #use agenda_agent to solve the current question
                    result = agenda_agent_.solve_question(question)
            elif specialized_agent == "Flight":
                logger.info("invoking Flights agent to answer the question")
                if not (flight_agent_):
                    # initialize agenda_agent and solve the current question
                    flight_agent_ = flight_agent.FlightReActAgent(
                        args = args,
                        model = args.model,
                    )
                    result = flight_agent_.answer_question(question)
                    # expect result to be a dict with keys "is_correct", "final_answer"
                else:
                    result = flight_agent_.answer_question(question)
            elif specialized_agent == "Yelp":
                logger.info("invoking Yelp agent to answer the question")
                if not(yelp_agent_):
                    yelp_agent_ = yelp_agent.YelpReActAgent(
                        model=args.model,
                        max_steps=args.max_steps,
                        logger =logger
                    )
                    result = yelp_agent_.solve_question(question)
                else:
                    result = yelp_agent_.solve_question(question)
            else:
                logger.error("Error: unsupported specialized agent to answer the question. Skipping")
                results.append({
                    "question_id": question.get("qid", "unknown"),
                    "question": question.get("question", ""),
                    "agent": specialized_agent,
                    "final_answer": None,
                    "expected_answer": question['answer'],
                    "is_correct": False,
                    "error": "wrong agent"
                    })
                continue
            result['agent'] = specialized_agent
            results.append(result)
            domain = question['qid'].split('-')[1]
            if domain.lower() != specialized_agent.lower():
                logger.info(f"meta agent incorrect. Should invoke {domain} agent but invoked {specialized_agent} agent")
            is_correct = result.get("is_correct", False)
            final_answer = result.get("final_answer", "")
            expected_answer = question.get("answer", "")
            if is_correct:
                # correct_count += 1
                print(f"CORRECT: \"{final_answer}\" matches expected \"{expected_answer}\"")
            else:
                print(f"INCORRECT: \"{final_answer}\" does not match expected \"{expected_answer}\"")
        except Exception as e:
            logger.error(f"Error processing question {question.get('qid', 'unknown')}: {str(e)}")
            print(f"ERROR: {str(e)}")
            results.append({
                "question_id": question.get("qid", "unknown"),
                "question": question.get("question", ""),
                "agent": specialized_agent,
                "final_answer": None,
                "expected_answer": question['answer'],
                "is_correct": False,
                "error": str(e)
            })
        # be nice
        time.sleep(1)

    with open(args.output, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)

    total_questions = len(results)
    for result in results:
        domain = result['question_id'].split('-')[1].lower()
        hardness = result['question_id'].split('-')[0].lower()
        if domain == result['agent'].lower():
            assessment['meta'][hardness]['correct'] += 1
            assessment['meta'][hardness]['total'] += 1
        else:
            assessment['meta'][hardness]['correct'] += 0
            assessment['meta'][hardness]['total'] += 1
        if result['is_correct']:
            assessment[domain][hardness]['correct'] += 1
            assessment[domain][hardness]['total'] += 1
        else:
            assessment[domain][hardness]['correct'] += 0
            assessment[domain][hardness]['total'] += 1

    # correctness_rate = (correct_count / total_questions) * 100 if total_questions > 0 else 0
    logger.info(f"Results saved to {args.output}")
    logger.info(f"Summary log saved to {summary_log_file}")
    log_summary(f"\n{''.join(['-' for _ in range(50)])}")
    log_summary(f"RESULTS SUMMARY")
    log_summary(f"{''.join(['-' for _ in range(50)])}")
    log_summary(f"Total questions answered: {total_questions}")
    print(f"\n=== RESULTS SUMMARY ===")
    print(f"Total questions answered: {total_questions}")
    for k, v in assessment.items():
        for k1, v1 in v.items():
            correct_count = v1['correct']
            correctness_rate = (v1['correct'] / v1['total']) * 100 if v1['total'] > 0 else 0
            log_summary(f"Correct answers for {k} {k1}: {correct_count}")
            log_summary(f"Correct answers for {k} {k1}: {correctness_rate:.2f}%\n")
            log_summary(f"\n{''.join(['-' for _ in range(50)])}")
            print(f"Correct answers for {k} {k1}: {correct_count}")
            print(f"Correct answers for {k} {k1}: {correctness_rate:.2f}%\n")
            print("========================")

if __name__ == "__main__":
    main()