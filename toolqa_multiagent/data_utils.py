import logging

import pandas as pd
import json

from toolqa_agent_utils import get_data_path

logger = logging.getLogger(__name__)
_GLOBAL_DB_CACHE = {}

class DataTools():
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
            msg = "Loaded the {} database from CACHE including the following columns: {}.".format(target_db, column_names)
            logger.info(msg)
            return "Loaded the {} database from CACHE".format(target_db)

        if target_db == 'flights':
            file_path = "{}/external_corpus/flights/Combined_Flights_2022.csv".format(self.path)
            self.data = pd.read_csv(file_path)
        elif target_db == 'coffee':
            file_path = "{}/external_corpus/coffee/coffee_price.csv".format(self.path)
            self.data = pd.read_csv(file_path)
        elif target_db =='airbnb':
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
                    column_name = command[0]
                    value = command[1]
                    self.data = self.data[self.data[column_name] >= value]
                elif '<=' in commands[i]:
                    command = commands[i].split('<=')
                    column_name = command[0]
                    value = command[1]
                    self.data = self.data[self.data[column_name] <= value]
                elif '>' in commands[i]:
                    command = commands[i].split('>')
                    column_name = command[0]
                    value = command[1]
                    self.data = self.data[self.data[column_name] > value]
                elif '<' in commands[i]:
                    command = commands[i].split('<')
                    column_name = command[0]
                    value = command[1]
                    self.data = self.data[self.data[column_name] < value]
                elif '=' in commands[i]:
                    command = commands[i].split('=')
                    column_name = command[0]
                    value = command[1]
                    self.data = self.data[self.data[column_name] == value]
                else:
                    self.data = ''
                    logger.error(f"invalid command: {commands[i]}")

                if len(self.data) == 0:
                    self.data = backup_data
                    return "No data found for the filtering query {}.".format(commands[i])
            except:
                return "we have failed when conducting the {} command. Please make changes.".format(commands[i])

        current_length = len(self.data)
        if len(self.data) > 0:
            return "Found {} data rows.".format(current_length)
        else:
            # convert to strings, with comma as column separator and '\n' as row separator
            return_answer = []
            for i in range(len(self.data)):
                outputs = []
                for attr in list(self.data.columns):
                    outputs.append(str(attr)+": "+str(self.data.iloc[i][attr]))
                outputs = ', '.join(outputs)
                return_answer.append(outputs)
            return_answer = '\n'.join(return_answer)
            return return_answer

    def get_value(self, argument):
        column = argument
        if len(self.data) == 1:
            return str(self.data.iloc[0][column])
        else:
            return ', '.join(self.data[column].tolist())

# if __name__ == "__main__":
#     db = DataTools()
#     print(db.db_loader('flights'))
#     print(db.data_filter('IATA_Code_Marketing_Airline=AA, Flight_Number_Marketing_Airline=5647, Origin=BUF, Dest=PHL, FlightDate=2022-04-20'))
#     print(db.get_value('DepTime'))

if __name__ == "__main__":
    # Setup basic logging configuration for testing
    logging.basicConfig(
        level=logging.INFO,  # This will show INFO and higher levels
        format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
    )

    db = DataTools()
    logger.info("Starting data tools test")
    try:
        logger.info(db.db_loader('flights'))
        logger.info("Successfully loaded flights database")

        logger.info(db.data_filter(
            'IATA_Code_Marketing_Airline=AA, Flight_Number_Marketing_Airline=5647, Origin=BUF, Dest=PHL, FlightDate=2022-04-20'))
        logger.info("Successfully filtered data")

        logger.info(db.get_value('DepTime'))
        logger.info("Successfully retrieved departure time")
    except Exception as e:
        logger.error(f"Test failed with error: {e}")
