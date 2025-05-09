import logging
from typing import List, TypedDict

import pandas as pd
from jsonlines import jsonlines
from mysql.connector.abstracts import MySQLConnectionAbstract
from mysql.connector.pooling import PooledMySQLConnection

import data_utils

class Question(TypedDict):
    qid: str
    question: str
    answer: str


def extract_numeric_value(result: str, is_integer: bool = False, decimal_places: int = 1) -> str:
    """
    Extract a clean numeric value from a SQL result string.

    Args:
        result: The SQL result string (e.g., "COUNT(*): 39" or "AverageDelayTime: 15.4")
        is_integer: If True, return as integer with no decimal places
        decimal_places: Number of decimal places to round to (if not is_integer)

    Returns:
        A clean numeric string (e.g., "39" or "15.4")
    """
    if not isinstance(result, str):
        return str(result)

    # If the result contains a label (has a colon)
    if ":" in result:
        # Split on the first colon and take the second part
        value_str = result.split(":", 1)[1].strip()
    else:
        value_str = result.strip()

    # Remove any % symbol if present
    value_str = value_str.replace("%", "").strip()

    try:
        # Convert to float first
        value_float = float(value_str)

        if is_integer:
            # Return as integer
            return str(int(value_float))
        else:
            # Round to specified decimal places and format
            value_rounded = round(value_float, decimal_places)
            format_str = f"{{:.{decimal_places}f}}"
            return format_str.format(value_rounded)
    except ValueError:
        # If conversion fails, return the original string
        return value_str


# "hard-flight-0000", "question": "What percentage of the flights from PIT were delayed on 2022-05-17?"
def delayed_flights(random_flights_df: pd.DataFrame, num_questions: int, start_question_id: int, conn: PooledMySQLConnection | MySQLConnectionAbstract) -> List[Question]:
    questions: List[Question] = []
    for _ in range(num_questions):
        if random_flights_df.empty:
            break
        sampled_row = random_flights_df.sample(1)

        # Convert the sampled row to a dictionary and extract the required columns
        sampled_dict = sampled_row.to_dict('records')[0]
        flight_date = sampled_dict['FlightDate']
        origin = sampled_dict['Origin']

        # query = (
        #     f"SELECT ROUND((SUM(CASE WHEN CAST(ArrDelay AS DECIMAL) >= 0 THEN 1 ELSE 0 END) * 100.0) / COUNT(_), 1) "
        #     f"AS DelayedPercentage FROM flights.flights_data WHERE Origin = '{origin}' AND FlightDate = '{flight_date}' AND Cancelled = '0'"
        # )

        query = (
            f"SELECT ROUND((SUM(CASE WHEN CAST(ArrDelay AS DECIMAL) >= 0 THEN 1 ELSE 0 END) * 100.0) / COUNT(*), 1) "
            f"AS DelayedPercentage FROM flights.flights_data WHERE Origin = '{origin}' AND FlightDate = '{flight_date}' AND Cancelled = '0'"
        )

        delayed_percentage_str = data_utils.execute_sql_with_conn(query, conn)

        question = f"What percentage of the flights from {origin} were delayed on {flight_date}?"
        answer = f"{delayed_percentage_str}%"
        questions.append({
            "qid": f"harder-flight-{start_question_id:04d}",
            "question": question,
            "answer": answer
        })
        start_question_id += 1

    return questions

# "hard-flight-0010", "question": "What is the average delay time of all the flights that departed from ERI on 2022-01-18?"
def average_departure_delay_times(random_flights_df: pd.DataFrame, num_questions: int, start_question_id: int, conn: PooledMySQLConnection | MySQLConnectionAbstract) -> List[Question]:
    questions: List[Question] = []
    for _ in range(num_questions):
        if random_flights_df.empty:
            break
        sampled_row = random_flights_df.sample(1)

        # Convert the sampled row to a dictionary and extract the required columns
        sampled_dict = sampled_row.to_dict('records')[0]
        flight_date = sampled_dict['FlightDate']
        origin = sampled_dict['Origin']

        query = (
            f"SELECT AVG(DepDelayMinutes) AS AverageDelayTime "
            f"FROM flights.flights_data "
            f"WHERE Origin = '{origin}' "
            f"AND FlightDate = '{flight_date}' "
            f"AND Cancelled = 0"
        )

        result = data_utils.execute_sql_with_conn(query, conn)
        answer = extract_numeric_value(result, is_integer=False, decimal_places=1)
        question = f"What is the average delay time of all the flights that departed from {origin} on {flight_date}?"
        questions.append({
            "qid": f"harder-flight-{start_question_id:04d}",
            "question": question,
            "answer": answer
        })
        start_question_id += 1

    return questions

# "hard-flight-0020", "question": "How many flights were diverted on 2022-01-14?"
def diverted_flights(random_flights_df: pd.DataFrame, num_questions: int, start_question_id: int, conn: PooledMySQLConnection | MySQLConnectionAbstract) -> List[Question]:
    questions: List[Question] = []
    for _ in range(num_questions):
        if random_flights_df.empty:
            break
        sampled_row = random_flights_df.sample(1)
        sampled_dict = sampled_row.to_dict('records')[0]
        flight_date = sampled_dict['FlightDate']

        query = (
            f"SELECT COUNT(*) FROM flights.flights_data WHERE FlightDate = '{flight_date}' "
            f"AND Cancelled = 0 "
            f"AND Diverted = 1"
        )

        result = data_utils.execute_sql_with_conn(query, conn)
        answer = extract_numeric_value(result, is_integer=True)
        question = f"How many flights were diverted on {flight_date}?"
        questions.append({
            "qid": f"harder-flight-{start_question_id:04d}",
            "question": question,
            "answer": answer
        })
        start_question_id += 1

    return questions

# hard-flight-0030", "question": "How many flights with a distance greater than 500 miles on 2022-01-02?"
def flights_greater_than_distance(random_flights_df: pd.DataFrame, num_questions: int, start_question_id: int, conn: PooledMySQLConnection | MySQLConnectionAbstract) -> List[Question]:
    questions: List[Question] = []
    for _ in range(num_questions):
        if random_flights_df.empty:
            break
        sampled_row = random_flights_df.sample(1)
        sampled_dict = sampled_row.to_dict('records')[0]
        flight_date = sampled_dict['FlightDate']
        distance = 500.0

        query = (
            f"SELECT COUNT(*) FROM flights.flights_data WHERE FlightDate = '{flight_date}' "
            f"AND Cancelled = 0 "
            f"AND Distance > {distance}"
        )

        result = data_utils.execute_sql_with_conn(query, conn)
        answer = extract_numeric_value(result, is_integer=True)
        question = f"How many flights with a distance greater than {distance} miles on {flight_date}?"
        questions.append({
            "qid": f"harder-flight-{start_question_id:04d}",
            "question": question,
            "answer": answer
        })
        start_question_id += 1

    return questions


# "hard-flight-0040", "question": "What is the average airtime of the flights from BZN to CLT host by American Airlines Inc.?"
def average_airtime(random_flights_df: pd.DataFrame, num_questions: int, start_question_id: int, conn: PooledMySQLConnection | MySQLConnectionAbstract) -> List[Question]:
    questions: List[Question] = []
    for _ in range(num_questions):
        if random_flights_df.empty:
            break
        sampled_row = random_flights_df.sample(1)

        # Convert the sampled row to a dictionary and extract the required columns
        sampled_dict = sampled_row.to_dict('records')[0]
        airline = sampled_dict['Airline']
        origin = sampled_dict['Origin']
        dest = sampled_dict['Dest']

        query = (
            f"SELECT AVG(AirTime) AS AverageAirTime "
            f"FROM flights.flights_data "
            f"WHERE Origin = '{origin}' "
            f"AND Dest = '{dest}' "
            f"AND Airline = '{airline}' "
            f"AND Cancelled = 0"
        )

        result = data_utils.execute_sql_with_conn(query, conn)
        answer = extract_numeric_value(result, is_integer=False, decimal_places=1)

        question = f"What is the average airtime of the flights from {origin} to {dest} hosted by {airline}?"
        questions.append({
            "qid": f"harder-flight-{start_question_id:04d}",
            "question": question,
            "answer": answer
        })
        start_question_id += 1

    return questions


# "hard-flight-0050", "question": "How many flights from SLC to EWR host by United Air Lines Inc.?"
def flights_to_by(random_flights_df: pd.DataFrame, num_questions: int, start_question_id: int, conn: PooledMySQLConnection | MySQLConnectionAbstract) -> List[Question]:
    questions: List[Question] = []
    for _ in range(num_questions):
        if random_flights_df.empty:
            break
        sampled_row = random_flights_df.sample(1)
        sampled_dict = sampled_row.to_dict('records')[0]
        origin = sampled_dict['Origin']
        dest = sampled_dict['Dest']
        airline = sampled_dict['Airline']

        query = (
            f"SELECT COUNT(*) FROM flights.flights_data "
            f"WHERE Origin = '{origin}' "
            f"AND Dest = {dest} "
            f"AND Airline = '{airline}' "
            f"AND Cancelled = 0 "
        )

        result = data_utils.execute_sql_with_conn(query, conn)
        answer = extract_numeric_value(result, is_integer=True)
        question = f"How many flights from {origin} to {dest} hosted by {airline}?"
        questions.append({
            "qid": f"harder-flight-{start_question_id:04d}",
            "question": question,
            "answer": answer
        })
        start_question_id += 1

    return questions


# "hard-flight-0060", "question": "What is the average flight time of G41015?"
def average_flight_times(random_flights_df: pd.DataFrame, num_questions: int, start_question_id: int, conn: PooledMySQLConnection | MySQLConnectionAbstract) -> List[Question]:
    questions: List[Question] = []
    for _ in range(num_questions):
        if random_flights_df.empty:
            break
        sampled_row = random_flights_df.sample(1)

        # Convert the sampled row to a dictionary and extract the required columns
        sampled_dict = sampled_row.to_dict('records')[0]
        code = sampled_dict['IATA_Code_Marketing_Airline']
        flight_number = sampled_dict['Flight_Number_Marketing_Airline']

        query = (
            f"SELECT AVG(AirTime) AS AverageAirTime "
            f"FROM flights.flights_data "
            f"WHERE IATA_Code_Marketing_Airline = '{flight_number}' "
            f"AND Flight_Number_Marketing_Airline = '{code}' "
            f"AND Cancelled = 0"
        )

        result = data_utils.execute_sql_with_conn(query, conn)
        answer = extract_numeric_value(result, is_integer=False, decimal_places=1)
        question = f"What is the average flight time of {code}{flight_number}?"
        questions.append({
            "qid": f"harder-flight-{start_question_id:04d}",
            "question": question,
            "answer": answer
        })
        start_question_id += 1

    return questions


# "hard-flight-0070", "question": "What is the fastest flight from BFL to DEN on 6?"
def fastest_flight_from_to(random_flights_df: pd.DataFrame, num_questions: int, start_question_id: int, conn: PooledMySQLConnection | MySQLConnectionAbstract) -> List[Question]:
    questions: List[Question] = []
    for _ in range(num_questions):
        if random_flights_df.empty:
            break
        sampled_row = random_flights_df.sample(1)

        # Convert the sampled row to a dictionary and extract the required columns
        sampled_dict = sampled_row.to_dict('records')[0]
        origin = sampled_dict['Origin']
        dest = sampled_dict['Dest']
        day_of_week = sampled_dict['DayOfWeek']

        query = (
            f"SELECT CONCAT(IATA_Code_Marketing_Airline, Flight_Number_Marketing_Airline) AS FlightDesignator "
            f"FROM flights.flights_data "
            f"WHERE Origin = '{origin}' "
            f"AND Dest = '{dest}' "
            f"AND DayOfWeek = '{day_of_week}' "
            f"AND Cancelled = 0 "
            f"AND AirTime IS NOT NULL "
            f"ORDER BY AirTime ASC "
            f"LIMIT 1;"
        )

        fastest_flight = data_utils.execute_sql_with_conn(query, conn)

        question = f"What is the fastest flight from {origin} to {dest} on day of week {day_of_week}?"
        answer = f"{fastest_flight}%"
        questions.append({
            "qid": f"harder-flight-{start_question_id:04d}",
            "question": question,
            "answer": answer
        })
        start_question_id += 1

    return questions


# "hard-flight-0080", "question": "What is the average speed of DL4130 from HPN to DTW (miles per minute)?"
def average_speed_for_flight(random_flights_df: pd.DataFrame, num_questions: int, start_question_id: int, conn: PooledMySQLConnection | MySQLConnectionAbstract) -> List[Question]:
    questions: List[Question] = []
    for _ in range(num_questions):
        if random_flights_df.empty:
            break
        sampled_row = random_flights_df.sample(1)

        # Convert the sampled row to a dictionary and extract the required columns
        sampled_dict = sampled_row.to_dict('records')[0]
        code = sampled_dict['IATA_Code_Marketing_Airline']
        flight_number = sampled_dict['Flight_Number_Marketing_Airline']
        origin = sampled_dict['Origin']
        dest = sampled_dict['Dest']

        query = (
            f"SELECT ROUND(AVG(Distance / AirTime), 3) AS AverageSpeed "
            f"FROM flights.flights_data "
            f"WHERE IATA_Code_Marketing_Airline = '{flight_number}' "
            f"AND Flight_Number_Marketing_Airline = '{code}' "
            f"AND Origin = '{origin}' "
            f"AND Dest = '{dest}' "
            f"AND Cancelled = 0 "
            f"AND AIRTIME > 0 "
            f"AND AIRTIME IS NOT NULL "
            f"AND Distance IS NOT NULL "
            f"AND Cancelled = 0"
        )

        average_speed = data_utils.execute_sql_with_conn(query, conn)

        question = f"What is the average speed of {code}{flight_number} from {origin} to {dest}?"
        answer = f"{average_speed}%"
        questions.append({
            "qid": f"harder-flight-{start_question_id:04d}",
            "question": question,
            "answer": answer
        })
        start_question_id += 1

    return questions

# "hard-flight-0091", "question": "What is the total number of flights operated by United Air Lines Inc. on 2022-05-27?"
def number_of_flights(random_flights_df: pd.DataFrame, num_questions: int, start_question_id: int, conn: PooledMySQLConnection | MySQLConnectionAbstract) -> List[Question]:
    questions: List[Question] = []
    for _ in range(num_questions):
        if random_flights_df.empty:
            break
        sampled_row = random_flights_df.sample(1)
        sampled_dict = sampled_row.to_dict('records')[0]
        flight_date = sampled_dict['FlightDate']
        airline = sampled_dict['Airline']

        query = (
            f"SELECT COUNT(*) FROM flights.flights_data WHERE FlightDate = '{flight_date}' "
            f"AND Cancelled = 0 "
            f"AND Airline = {airline}"
        )

        num_flights = data_utils.execute_sql_with_conn(query, conn)

        question = f"What is the total number of flights operated by {airline} on {flight_date}?"
        answer = f"{num_flights}%"
        qa = {
            "qid": f"harder-flight-{start_question_id:04d}",
            "question": question,
            "answer": answer
        }
        questions.append(qa)
        start_question_id += 1

    return questions


def select_random_flights(conn: PooledMySQLConnection | MySQLConnectionAbstract) -> pd.DataFrame:
    # The harder questions don't involve any flights that were cancelled
    random_query = (
        f"SELECT * "
        f"FROM flights.flights_data "
        f"WHERE (FlightDate, Origin, IATA_Code_Marketing_Airline) IN ( "
        f"SELECT FlightDate, Origin, IATA_Code_Marketing_Airline "
        f"FROM flights.flights_data "
        f"WHERE Cancelled = 0 "
        f"GROUP BY FlightDate, Origin, IATA_Code_Marketing_Airline "
        f"HAVING COUNT(*) > 5 "
        f") "
        f"AND Cancelled = 0 "
        f"ORDER BY RAND() "
        f"LIMIT 1000;"
    )

    logging.info("Getting 1000 random flights")
    df = pd.read_sql_query(random_query, conn)

    return df

def main():
    logging.basicConfig(
        level=logging.INFO,  # This will show INFO and higher levels
        format='%(levelname)s - %(message)s'
    )

    # Execute functions in order
    functions = [
        delayed_flights,
        average_departure_delay_times,
        diverted_flights,
        flights_greater_than_distance,
        average_airtime,
        flights_to_by,
        average_flight_times,
        fastest_flight_from_to,
        average_speed_for_flight,
        number_of_flights
    ]

    conn = None
    try:
        conn = data_utils.get_conn()
        # Select a thousand random flights from flights.flights_data
        random_flights_df = select_random_flights(conn)
        num_questions = 10
        start_question_id = 0

        # Create the output file initially with 'w' mode to clear it
        with jsonlines.open('../../../data/questions/hard/flight-harder.jsonl', mode='w') as writer:
            # Write an empty list to initialize the file, then close it
            pass

        for func in functions:
            logging.info(f"Running {func.__name__} for question_id {start_question_id:04d}")
            questions = func(random_flights_df, num_questions, start_question_id, conn)

            # Now open in 'a' mode for append operations during the loop
            with jsonlines.open('../../../data/questions/hard/flight-harder.jsonl', mode='a') as writer:
                for row in questions:
                    writer.write(row)

            start_question_id += len(questions)
            logging.info(f"Completed {func.__name__}, next question_id: {start_question_id:04d}")

    except (ValueError, ConnectionError) as e:
        # Handle connection failure
        logging.error(f"Database connection failed: {e}")
    except Exception as e:
        # Handle other errors
        logging.error(f"Unexpected error: {e}")
    finally:
        # Ensure connection is closed even if an error occurs
        if conn is not None and conn.is_connected():
            conn.close()
            logging.info("Database connection closed")


if __name__ == '__main__':
    main()