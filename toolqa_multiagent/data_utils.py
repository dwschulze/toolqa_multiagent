import logging
import os

import pandas as pd
import json

from mysql.connector import MySQLConnection
from mysql.connector.abstracts import MySQLConnectionAbstract
from mysql.connector.pooling import PooledMySQLConnection

from toolqa_agent_utils import get_data_path
import mysql.connector as msql

logger = logging.getLogger(__name__)
_GLOBAL_DB_CACHE = {}


class DataToolsForCsv():
    def __init__(self):
        self.data = None
        self.path = get_data_path()
        self.current_db = None

    def db_loader(self, target_db):
        global _GLOBAL_DB_CACHE
        if target_db in _GLOBAL_DB_CACHE:
            logger.info(f"Using cached {target_db} database")  # Optional debugging message
            self.data = _GLOBAL_DB_CACHE[target_db]
            self.current_db = target_db
            column_names = ', '.join(self.data.columns.tolist())
            msg = "Loaded the {} database from CACHE including the following columns: {}.".format(target_db,
                                                                                                  column_names)
            logger.info(msg)
            return "Loaded the {} database from CACHE".format(target_db)

        if target_db == 'flights':
            file_path = "{}/external_corpus/flights/Combined_Flights_2022.csv".format(self.path)
            self.data = pd.read_csv(file_path)
        elif target_db == 'coffee':
            file_path = "{}/external_corpus/coffee/coffee_price.csv".format(self.path)
            self.data = pd.read_csv(file_path)
        elif target_db == 'airbnb':
            file_path = "{}/external_corpus/airbnb/Airbnb_Open_Data.csv".format(self.path)
            self.data = pd.read_csv(file_path)
        elif target_db == 'yelp':
            data_file = open("{}/external_corpus/yelp/yelp_academic_dataset_business.json".format(self.path))
            data = []
            for line in data_file:
                data.append(json.loads(line))
            self.data = pd.DataFrame(data)
            data_file.close()
        self.data = self.data.astype(str)
        _GLOBAL_DB_CACHE[target_db] = self.data
        self.current_db = target_db
        column_names = ', '.join(self.data.columns.tolist())
        msg = "Loaded the {} database from DISK including the following columns: {}.".format(target_db, column_names)
        logger.info(msg)
        return "Loaded the {} database from DISK".format(target_db)

    def data_filter(self, argument):
        backup_data = self.data
        commands = argument.split(', ')

        for i in range(len(commands)):
            try:
                # commands[i] = commands[i].replace(' ', '')
                if '>=' in commands[i]:
                    command = commands[i].split('>=')
                    column_name = command[0].strip("'\"")
                    value = command[1].strip("'\"")
                    self.data = self.data[self.data[column_name] >= value]
                elif '<=' in commands[i]:
                    command = commands[i].split('<=')
                    column_name = command[0].strip("'\"")
                    value = command[1].strip("'\"")
                    self.data = self.data[self.data[column_name] <= value]
                elif '>' in commands[i]:
                    command = commands[i].split('>')
                    column_name = command[0].strip("'\"")
                    value = command[1].strip("'\"")
                    self.data = self.data[self.data[column_name] > value]
                elif '<' in commands[i]:
                    command = commands[i].split('<')
                    column_name = command[0].strip("'\"")
                    value = command[1].strip("'\"")
                    self.data = self.data[self.data[column_name] < value]
                elif '=' in commands[i]:
                    command = commands[i].split('=')
                    column_name = command[0].strip("'\"")
                    value = command[1].strip("'\"")
                    self.data = self.data[self.data[column_name] == value]
                else:
                    # self.data = ''
                    logger.error(f"invalid command: {commands[i]}")

                if len(self.data) == 0:
                    self.data = backup_data
                    msg = "No data found for the filtering query {}.".format(commands[i])
                    logger.error(msg)
                    return msg

            except Exception as ex:
                msg = f"Command '{commands[i]}' failed: {ex}"
                logger.error(msg)
                return msg

        return "Found {} data rows.".format(len(self.data))

    def get_value(self, argument):
        column = argument
        if len(self.data) == 1:
            return str(self.data.iloc[0][column])
        else:
            return ', '.join(self.data[column].tolist())


def flights_table_query(col_names: [], where_params: dict):
    columns_str = ", ".join(col_names)
    sql_query = f"SELECT {columns_str} FROM flights.flights_data"

    where_clause = ''
    for key, value in where_params.items():
        clean_value = str(value).strip("'")
        if len(where_clause) == 0:
            where_clause = f"WHERE {key}='{clean_value}'"
        else:
            where_clause = where_clause + f" AND {key}='{clean_value}'"
    if where_clause != '':
        sql_query += " " + where_clause

    result_set = execute_sql(sql_query)

    return result_set


def execute_sql(sql_cmd: str) -> str:
    """
    Executes sql command and returns the result
    """
    conn = None
    cursor = None
    try:
        conn = msql.connect(host=os.getenv("DB_HOST"),
                            user=os.getenv("DB_USER"),
                            password=os.getenv("DB_PWD"))

        if conn.is_connected():
            cursor = conn.cursor()
            cursor.execute(sql_cmd)

            column_names = [i[0] for i in cursor.description]
            rows = cursor.fetchall()

            rows_string = []
            for row in rows:
                current_row = [column_names[i] + ": " + str(row[i]) for i in range(len(row))]
                current_row = ', '.join(current_row)
                rows_string.append(current_row)
            rows_string = '\n'.join(rows_string)
        else:
            rows_string = "not able to retrieve data from database"

    except Exception as e:
        rows_string = f"not able to connect to database: {str(e)}"

    finally:
        # Clean up resources regardless of success or failure
        if cursor is not None:
            cursor.close()
        if conn is not None and conn.is_connected():
            conn.close()

    return rows_string


def get_conn(database_name: str = None) -> PooledMySQLConnection | MySQLConnectionAbstract:
    """
    Get a database connection to a specific database, raising appropriate exceptions if connection fails.

    Args:
        database_name: Name of the database to connect to (optional)

    Returns:
        MySQLConnection: A connected MySQL database connection

    Raises:
        ValueError: If environment variables are missing
        ConnectionError: If database connection fails
    """
    # Validate environment variables
    db_host = os.getenv("DB_HOST")
    db_user = os.getenv("DB_USER")
    db_pwd = os.getenv("DB_PWD")

    if not db_host:
        msg = "Missing DB_HOST environment variable"
        logger.error(msg)
        raise ValueError(msg)
    if not db_user:
        msg = "Missing DB_USER environment variable"
        logger.error(msg)
        raise ValueError(msg)
    if not db_pwd:
        msg = "Missing DB_PWD environment variable"
        logger.error(msg)
        raise ValueError(msg)

    # Build connection parameters
    conn_params = {
        "host": db_host,
        "user": db_user,
        "password": db_pwd
    }

    # Add database parameter if specified
    if database_name:
        conn_params["database"] = database_name

    try:
        conn = msql.connect(**conn_params)

        # Test connection
        if not conn.is_connected():
            msg = "Connection created but is not connected"
            logger.error(msg)
            raise ConnectionError(msg)

        logger.debug(f"Database connection established successfully{' to ' + database_name if database_name else ''}")
        return conn

    except msql.Error as e:
        msg = f"Failed to connect to database: {str(e)}"
        logger.error(msg)
        raise ConnectionError(msg) from e

    except Exception as e:
        msg = f"Unexpected error connecting to database: {str(e)}"
        logger.error(msg)
        raise ConnectionError(msg) from e


def execute_sql_with_conn(sql_cmd: str, conn: PooledMySQLConnection | MySQLConnectionAbstract) -> str:
    """
    Executes sql command using the conn and returns the result
    """
    cursor = None
    try:
        if not conn.is_connected():
            raise ConnectionError("Database connection is not active")

        cursor = conn.cursor()
        cursor.execute(sql_cmd)

        column_names = [i[0] for i in cursor.description]
        rows = cursor.fetchall()

        rows_string = []
        for row in rows:
            current_row = [column_names[i] + ": " + str(row[i]) for i in range(len(row))]
            current_row = ', '.join(current_row)
            rows_string.append(current_row)
        rows_string = '\n'.join(rows_string)

    except Exception as e:
        rows_string = f"Exception: {str(e)}"

    finally:
        # Clean up resources regardless of success or failure
        if cursor is not None:
            cursor.close()

    return rows_string


def test_flights_csv():
    # Setup basic logging configuration for testing
    logging.basicConfig(
        level=logging.INFO,  # This will show INFO and higher levels
        format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
    )

    db = DataToolsForCsv()
    logger.info("Starting data tools test")
    try:
        logger.info(db.db_loader('flights'))
        logger.info("Successfully loaded flights database")

        # logger.info(db.data_filter(
        #     'IATA_Code_Marketing_Airline=AA, Flight_Number_Marketing_Airline=5647, Origin=BUF, Dest=PHL, FlightDate=2022-04-20'))
        # logger.info("Successfully filtered data")
        s = "Flight_Number_Marketing_Airline=348, FlightDate=2022-06-29, Origin=OGG, Dest=ORD, IATA_Code_Marketing_Airline='UA'"
        logger.info(db.data_filter(s))
        logger.info("Successfully filtered data")

        logger.info(db.get_value('DepTime'))
        logger.info("Successfully retrieved departure time")
    except Exception as e:
        logger.error(f"Test failed with error: {e}")


def test_flights_mysql():
    # Setup basic logging configuration for testing
    logging.basicConfig(
        level=logging.INFO,  # This will show INFO and higher levels
        format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
    )

    sarr = [
        'IATA_Code_Marketing_Airline=AA, Flight_Number_Marketing_Airline=5647, Origin=BUF, Dest=PHL, FlightDate=2022-04-20',
        "Flight_Number_Marketing_Airline=348, FlightDate=2022-06-29, Origin=OGG, Dest=ORD, IATA_Code_Marketing_Airline='UA'"
    ]

    where_clause_params_list = []

    for s in sarr:
        # Split by comma and strip whitespace
        pairs = [pair.strip() for pair in s.split(',')]

        # Create the dictionary by splitting each pair at the equals sign
        # result = {}
        # for pair in pairs:
        #     key, value = pair.split('=')
        #     result[key] = value
        result = {pair.split('=')[0]: pair.split('=')[1] for pair in [p.strip() for p in s.split(',')]}
        where_clause_params_list.append(result)
    col_names = "FlightDate,Airline,Origin,Dest,Cancelled,Diverted,CRSDepTime,DepTime"
    column_list = col_names.split(',')
    for where_params in where_clause_params_list:
        logger.info(f"col_names: {column_list}, where_params: {where_params}")
        result_set = flights_table_query(column_list, where_params)
        logger.info(f"result_set: {result_set}")


if __name__ == "__main__":
    # test_flights_csv()
    test_flights_mysql()
