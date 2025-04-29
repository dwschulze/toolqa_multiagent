import argparse
import itertools
import logging

from jsonlines import jsonlines

import toolqa_agent_utils
from toolqa_multiagent import agenda, flight

logger = logging.getLogger(__name__)

def parse_questions(arg):
    try:
        domain, hardness, start_index, num_questions = arg.split(',')
        return domain, hardness, int(start_index), int(num_questions)
    except (ValueError, TypeError):
        raise argparse.ArgumentTypeError("Questions must be domain, hardness, start index and number of questions")

def load_questions(questions_tuples):

    data_dir = toolqa_agent_utils.get_data_path()
    questions = []
    for questions_tuple in questions_tuples:
        domain, hardness, start_index, num_questions = questions_tuple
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
                        "id": line.get("qid", f"q_{len(questions)}"),
                        "question": line.get("question", ""),
                        "answer": line.get("answer", "")
                    }
                    questions.append(question)
                except jsonlines.InvalidLineError as e:
                    print(f"Error on line {line_number}: {e}")
                except Exception as e:
                    print(f"Unexpected error on line {line_number}: {e}")

    return questions

# --questions is a tuple of the form domain,hardness,start_index,num_questions that is
# comma separated with no spaces.
# python main.py --questions flight,easy,15,15 --questions agenda,hard,10,20
def solve_flight_questions(loaded_questions, args):
    _, flight_questions = toolqa_agent_utils.separate_questions(loaded_questions)
    flight.flight_agent.run_flight_agent(flight_questions, args)


def solve_agenda_questions(loaded_questions, args):
    agenda_questions, _ = toolqa_agent_utils.separate_questions(loaded_questions)
    agenda.agenda_agent.run_agenda_agent(agenda_questions, args)


def main():
    parser = argparse.ArgumentParser(description="Run the ReAct agent with optional entity summarization on the Agenda dataset")
    parser.add_argument("--model", type=str, default="gpt-4o", help="The OpenAI model to use")
    parser.add_argument("--max-steps", type=int, default=10, help="Maximum number of reasoning steps")
    parser.add_argument("--output", type=str, default="results_entities.json", help="Output file for results")
    parser.add_argument("--debug", action="store_true", help="Enable debug logging")
    parser.add_argument("--use-entity-summary", action="store_true", help="Use entity summarization instead of raw retrieval data")
    parser.add_argument("--chroma-db-path", type=str, default="data/chroma_db/agenda", help="Path to the Chroma DB folder")
    parser.add_argument("--questions", type=parse_questions, action="append", help='Format: domain,hardness,start_index,num_questions (comma-separated, no spaces)')

    args = parser.parse_args()

    if args.debug:
        logger.setLevel(logging.DEBUG)

    questions = []
    if args.questions:
        for domain, hardness, start_index, num_questions in args.questions:
            questions.append((domain, hardness, start_index, num_questions))

    if len(questions) == 0:
        print("No questions provided")
        exit(1)

    loaded_questions = load_questions(questions)

    # meta.meta_agent.solve_questions(loaded_questions, args)

    # These are development shortcuts
    solve_flight_questions(loaded_questions, args)
    solve_agenda_questions(loaded_questions, args)


if __name__ == '__main__':
    main()