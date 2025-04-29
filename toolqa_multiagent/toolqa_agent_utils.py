import logging
from pathlib import Path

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