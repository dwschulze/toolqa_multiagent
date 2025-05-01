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
#    - WOLFRAMALPHA_API_KEY
#    - DB_HOST
#    - DB_USER
#    - DB_PWD
#    - CHROMA_DB_PATH
#
#
#
"""
import os
import json
import openai
import re
from typing import List, Dict, Any, Tuple, Optional, Union
from dotenv import load_dotenv
import chromadb
import mysql.connector as msql
from pathlib import Path
import csv

load_dotenv()

class MetaAgent:
    """Meta agent to work with specialized agents to answer ToolQA questions."""

    def __init__(self, logger: Any, model: str = "gpt-4o"):
        """
        Initialize the meta agent.
        Check chromaDB and other knowledge bases

        Args:
            model: The OpenAI model to use
            logger: logger for logging
        """
        self.model = model
        self.client = openai.OpenAI(
            api_key=os.getenv("OPENAI_API_KEY")
            )
        self.chroma_db_path = os.getenv("CHROMA_DB_PATH")
        self.db_host = os.getenv("DB_HOST")
        self.db_user = os.getenv("DB_USER")
        self.db_pwd = os.getenv("DB_PWD")
        self.using_chroma_db = False
        # self.agenda_db = False
        self.flights_db = False
        self.yelp_db = False
        self.logger = logger

        self.check_knowledge_dbs()

    def check_knowledge_dbs(self):
        #check if chromadb exists
        if not(os.path.exists(self.chroma_db_path)):
            # print("XX Could not find chromaDB path. Please check")
            self.logger.error("XX Could not find chromaDB path. Please check")
            self.using_chroma_db = False
        else:
            try:
                chroma_client = chromadb.PersistentClient(path=self.chroma_db_path)
                collection_names = chroma_client.list_collections()

                if collection_names:
                    first_collection_name = collection_names[0].name
                    # print(f"Found existing collection in chromaDB: {first_collection_name}")
                    agenda_collection = chroma_client.get_collection(name=first_collection_name)
                    # print(f"Successfully connected to chromaDB and found collection '{first_collection_name}'")
                    self.logger.info(f"Successfully connected to chromaDB and found collection '{first_collection_name}'")
                    self.using_chroma_db = True
                    try:
                        collection_count = agenda_collection.count()
                        # print(f"Collection '{first_collection_name}' has {collection_count} documents")
                        self.logger.info(f"Collection '{first_collection_name}' has {collection_count} documents")
                        if collection_count == 0:
                            # print("WARNING: Collection is empty.")
                            self.logger.warning("ChromaDB collection is empty.")
                            self.using_chroma_db = False
                    except Exception as e:
                        # print(f"XX Error examining collection data: {e}")
                        self.logger.error(f"Error examining collection data: {e}")
                        self.using_chroma_db = False
                else:
                    # print("XX No collections found in the specified directory. Please check")
                    self.logger.error("XX No collections found in the specified directory. Please check")
                    self.using_chroma_db = False
            except Exception as e:
                # print(f"XX Could not connect to chromaDB to check collections: {e}")
                self.logger.error(f"XX Could not connect to chromaDB to check collections: {e}")
                self.using_chroma_db = False

        # check other required knowledge bases
        # print("checking flights knowledge base")
        self.logger.info("checking flights knowledge base")
        data_dir = Path(__file__).parent.parent.parent.joinpath('data')
        file_path = f"{data_dir}/external_corpus/flights/Combined_Flights_2022.csv"
        if not(os.path.isfile(file_path)):
            # print("XX Could not find knowledge base for flights data. Please check")
            self.logger.error("XX Could not find knowledge base for flights data. Please check")
            self.flights_db = False
        else:
            # try:
            #     with open(file_path, 'r') as file:
            #         csv_reader = csv.reader(file)
            #         row_count = sum(1 for row in csv_reader)
            #         if row_count > 0:
            #             # print(f"Able to find flights knowledge base and found {row_count} records")
            #             self.logger.info(f"Able to find flights knowledge base and found {row_count} records")
            #             self.flights_db = True
            #         else:
            #             # print(f"Able to find flights knowledge base but found 0 record")
            #             self.logger.warning(f"Able to find flights knowledge base but found 0 record")
            #             self.flights_db = False
            # except Exception as e:
            #     # print(f"Not able to investigate flights knowledge base")
            #     self.logger.error(f"Not able to investigate flights knowledge base")
            #     self.flights_db = False
            self.logger.info(f"Able to find flights knowledge base")
            self.flights_db = True
        
        #check knowledge base in db
        try:
            conn = msql.connect(host=self.db_host, 
                                user=self.db_user, 
                                password=self.db_pwd)
            if conn.is_connected():
                # print(f"Able to connect to DB instance {self.db_host}")
                self.logger.info(f"Able to connect to DB instance {self.db_host}")
                # print("checking flights database and flights_data table")
                # self.logger.info("checking flights database and flights_data table")
                # try:
                #     sql_cmd = "SELECT count(*) from flights.flights_data"
                #     record_count = self.check_record_count(conn, sql_cmd)
                #     if record_count > 0:
                #         print(f"Able to connect to flights.flights_data and found {record_count} records")
                #         self.logger.info(f"Able to connect to flights.flights_data and found {record_count} records")
                #         self.flights_db = True
                #     else:
                #         print("flights.flights_data has 0 records.")
                #         self.logger.warning("flights.flights_data has 0 records.")
                #         self.flights_db = False
                # except Exception as e:
                #     print(f"XX Not able to check flights.flights_data table. Please check if the table exists.")
                #     self.logger.error(f"XX Not able to check flights.flights_data table. Please check if the table exists.")
                #     self.flights_db = False
                # print("checking agenda database and agenda_data table")
                # self.logger.info("checking agenda database and agenda_data table")
                # try:
                #     sql_cmd = "SELECT count(*) from agenda.agenda_data"
                #     record_count = self.check_record_count(conn, sql_cmd)
                #     if record_count > 0:
                #         print(f"Able to connect to agenda.agenda_data and found {record_count} records")
                #         self.logger.info(f"Able to connect to agenda.agenda_data and found {record_count} records")
                #         self.agenda_db = True
                #     else:
                #         print("agenda.agenda_data has 0 records.")
                #         self.logger.warning("agenda.agenda_data has 0 records.")
                #         self.agenda_db = False
                # except Exception as e:
                #     print(f"XX Not able to check agenda.agenda_data table. Please check if the table exists.")
                #     self.logger.error(f"XX Not able to check agenda.agenda_data table. Please check if the table exists.")
                #     self.agenda_db = False
                # print("checking yelp database and yelp_data table")
                self.logger.info("checking yelp database and yelp_data table")
                try:
                    sql_cmd = "SELECT count(*) from yelp.yelp_data"
                    record_count = self.check_record_count(conn, sql_cmd)
                    if record_count > 0:
                        # print(f"Able to connect to yelp.yelp_data and found {record_count} records")
                        self.logger.info(f"Able to connect to yelp.yelp_data and found {record_count} records")
                        self.yelp_db = True
                    else:
                        # print("yelp.yelp_data has 0 records.")
                        self.logger.warning("yelp.yelp_data has 0 records.")
                        self.yelp_db = False
                except Exception as e:
                    # print(f"XX Not able to check agenda.agenda_data table. Please check if the table exists.")
                    self.logger.error(f"XX Not able to check agenda.agenda_data table. Please check if the table exists.")
                    self.yelp_db = False
            else:
                # print(f"XX Not able to connect to DB instance {self.db_host}. Please check.")
                self.logger.error(f"XX Not able to connect to DB instance {self.db_host}. Please check.")
                self.agenda_db = False
                self.flights_db = False
                self.yelp_db = False
        except Exception as e:
            # print(f"XX Not able to connect to DB instance {self.db_host} based on provided credentials. Please check.")
            self.logger.error(f"XX Not able to connect to DB instance {self.db_host} based on provided credentials. Please check.")
            self.agenda_db = False
            self.flights_db = False
            self.yelp_db = False

    def __call__(self, question: str) -> str:
        messages = [
            {"role": "system", "content": self.get_system_prompt()},
            {"role": "user", "content": question}
        ]
        result = self.execute(messages)
        return result

    def execute(self, messages)  -> str:
        try:
            completion = self.client.chat.completions.create(
                model=self.model, 
                messages=messages,
                temperature=0.7,
                max_tokens=100
            )
            response_message = completion.choices[0].message
            content = response_message.content
            # print(content)
            agent_match = re.search(
                        r'\{.+\}',
                        content
                    )
            if agent_match:
                try:
                    match = agent_match.group().strip()
                    match = json.loads(match)['Agent']
                except Exception as e:
                    match = None
            else:
                match = None
        except Exception as e:
            match = None
        return match
    
    def check_record_count(self, conn: Any, sql_cmd: str) -> int:
        try:
            cursor = conn.cursor()
            cursor.execute(sql_cmd)
            rows = cursor.fetchall()
            record_count = int(rows[0][0])
            cursor.close()
        except:
            record_count = 0

        return record_count
 

    def get_system_prompt(self) -> str:
        """
        Return the system prompt for the agent, including best-practice guidelines if available.
        """
        
        guidelines = """You are an intelligent meta agent who works with a crew of agents to answer user's questsions. The questions come from the following domains:
    1. Agenda questions about people's schedules such as:
        When did Grace attend Broadway Show on 2022/02/17?
        How many people are unavailble between 1:00 PM and 3:00 PM on 2022/06/17 in the agenda table?
    2. Flight questions such as:
        What was the departure time of the AA2792 flight from SAT to DFW on 2022-01-07?
        What percentage of the flights from CLE were delayed on 2022-04-09?
    3. Yelp questions such as:
        What is the postal code of Ceviche Tapas Bar & Restaurant in Clearwater, FL?
        Which Dentists business has the highest star rating in Wenonah, NJ?

Your job is to invoke the proper subagent based on the user question. Your response should be in the format as below:

{"Agent": "agent name"}

The available agents are Agenda, Flight, and Yelp"""

        return guidelines
    