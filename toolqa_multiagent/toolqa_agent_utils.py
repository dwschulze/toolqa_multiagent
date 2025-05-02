import logging
import os
from pathlib import Path
import wolframalpha

logger = logging.getLogger(__name__)

def get_data_path():
    return Path(__file__).parent.parent.joinpath('data')

def separate_questions(questions):

    flight_questions = []
    agenda_questions = []
    for question in questions:
        id = question['id']
        if 'agenda' in id:
            agenda_questions.append(question)
        elif 'flight' in id:
            flight_questions.append(question)

    return agenda_questions, flight_questions


def exec_python_code(python_code_str: str) -> str:
    global_var_ans = {"ans": 0}
    exec(python_code_str, global_var_ans)
    return str(global_var_ans['ans'])

num_wolfram_calls = 0
def WolframAlphaCalculator(input_query: str):
    global num_wolfram_calls
    num_wolfram_calls += 1
    print(f"{num_wolfram_calls} Wolfram calls")
    # wolfram_alpha_appid = os.getenv("WOLFRAMALPHA_API_KEY")
    wolfram_alpha_appid = os.environ['WOLFRAMALPHA_API_KEY']
    wolfram_client = wolframalpha.Client(wolfram_alpha_appid)
    res = wolfram_client.query(input_query)
    assumption = next(res.pods).text
    answer = next(res.results).text
    # return f"Assumption: {assumption} \nAnswer: {answer}"
    return answer


if __name__ == "__main__":
    print("\nPython code:")
    python_code = "ans = [x for x in [2.0, -1.0, -2.0] if x > 0]"
    global_var = {"ans": 0}
    answer = exec_python_code(python_code)
    print(answer)

    print("\n\nWolfram")
    query = 'mean(247.0, 253.0, 230.0, 264.0, 254.0, 275.0, 227.0, 258.0, 245.0, 253.0, 242.0, 229.0, 259.0, 253.0)'
    print(WolframAlphaCalculator(query))

