import csv
import time
import random
import jsonlines
import pandas as pd
import math

# This was converted from hard_flight.ipynb in the original ToolQA project
def question11_gen(data, num_questions_per_template, questions, question_id):
    print(len(data))
    new_data = data.loc[data["Cancelled"]==True]
    print(len(new_data))
    candidate_list = []
    for i in range(len(new_data)):
        candidate_list.append([new_data.iloc[i]["FlightDate"], new_data.iloc[i]["Origin"]])
    print(len(candidate_list))
    flight_date = None
    origin = None
    row_idx = 0
    while question_id < num_questions_per_template:
        random_indices = random.randint(0, len(candidate_list)-1)
        flightdate = candidate_list[random_indices][0]
        origin = candidate_list[random_indices][1]
        num_total = len(data.loc[(data["FlightDate"] == flightdate) & (data["Origin"] == origin)])
        num_cancelled = len(data.loc[(new_data["FlightDate"] == flightdate) & (data["Origin"] == origin) & (data["Cancelled"] == True)])
        if num_cancelled > 0:
            question = "What percentage of the flights from {} were delayed on {}?".format(origin, flightdate)
            answer = "{:.1f}".format(num_cancelled / num_total * 100)+"%"
            questions.append({"qid": "hard-flight-{:0>4d}".format(question_id), "question":question, "answer":answer})
            question_id += 1
    return questions, question_id

def question12_gen(data, num_questions_per_template, questions, question_id):
    origin_list = data["Origin"].unique()
    print(len(origin_list))
    flightdate_list = data["FlightDate"].unique()
    print(len(flightdate_list))
    target = question_id + num_questions_per_template
    while question_id < target:
        origin_idx = random.randint(0, len(origin_list)-1)
        flightdate_idx = random.randint(0, len(flightdate_list)-1)
        origin = origin_list[origin_idx]
        flightdate = flightdate_list[flightdate_idx]
        sub_table = data.loc[(data["Origin"] == origin) & (data["FlightDate"] == flightdate)]
        total_delay = 0
        num_delay = 0
        for row_id in range(len(sub_table)):
            if not math.isnan(sub_table.iloc[row_id]["DepDelayMinutes"]):
                num_delay += 1
                total_delay += float(sub_table.iloc[row_id]["DepDelayMinutes"])
        if num_delay != 0:
            avg_delay = total_delay / len(sub_table)
            question = "What is the average delay time of all the flights that departed from {} on {}?".format(origin, flightdate)
            answer = "{:.1f}".format(avg_delay)
            questions.append({"qid": "hard-flight-{:0>4d}".format(question_id), "question":question, "answer":answer})
            question_id += 1
    return questions, question_id

def question13_gen(data, num_questions_per_template, questions, question_id):
    flightdate_list = data["FlightDate"].unique()
    # for date in flightdate_list:
    target = question_id + num_questions_per_template
    while question_id < target:
        date_idx = random.randint(0, len(flightdate_list)-1)
        date = flightdate_list[date_idx]
        num_diverted = len(data.loc[(data["FlightDate"] == date) & (data["Diverted"] == True)])
        num_total = len(data.loc[(data["FlightDate"] == date)])
        question = "How many flights were diverted on {}?".format(date)
        answer = str(num_diverted)
        questions.append({"qid": "hard-flight-{:0>4d}".format(question_id), "question":question, "answer":answer})
        question_id += 1
    return questions, question_id

def question14_gen(data, num_questions_per_template, questions, question_id):
    flightdate_list = data["FlightDate"].unique()
    # for date in flightdate_list:
    target = question_id + num_questions_per_template
    while question_id < target:
        date_idx = random.randint(0, len(flightdate_list)-1)
        date = flightdate_list[date_idx]
        num = len(data.loc[(data["FlightDate"] == date) & (data["Distance"] > 300.0)])
        question = "How many flights with a distance greater than 500 miles on {}?".format(date)
        answer = str(num)
        questions.append({"qid": "hard-flight-{:0>4d}".format(question_id), "question":question, "answer":answer})
        question_id += 1
    return questions, question_id

def question15_gen(data, num_questions_per_template, questions, question_id):
    # What is the average airtime of the flights from {origin} to {dest} host by {airline}?
    airline_list = data["Airline"].unique()
    target = question_id + num_questions_per_template
    while question_id < target:
        airline_idx = random.randint(0, len(airline_list)-1)
        airline = airline_list[airline_idx]
        sub_table = data.loc[(data["Airline"] == airline)]

        origin_list = sub_table["Origin"].unique()
        origin_idx = random.randint(0, len(origin_list)-1)
        origin = origin_list[origin_idx]
        sub_table = sub_table.loc[(sub_table["Origin"] == origin)]

        dest_list = sub_table["Dest"].unique()
        dest_idx = random.randint(0, len(dest_list)-1)
        dest = dest_list[dest_idx]
        sub_table = sub_table.loc[(sub_table["Dest"] == dest)]
        if len(sub_table) != 0:
            sum_airtime = 0
            num_airtime = 0
            for row_id in range(len(sub_table)):
                if not math.isnan(sub_table.iloc[row_id]["AirTime"]):
                    sum_airtime += sub_table.iloc[row_id]["AirTime"]
                    num_airtime += 1
            if num_airtime != 0:
                avg_airtime = sum_airtime / num_airtime
                question = "What is the average airtime of the flights from {} to {} host by {}?".format(origin, dest, airline)
                answer = "{:.1f} minutes".format(avg_airtime)
                questions.append({"qid": "hard-flight-{:0>4d}".format(question_id), "question":question, "answer":answer})
                question_id += 1
    return questions, question_id

def question16_gen(data, num_questions_per_template, questions, question_id):
    airline_list = data["Airline"].unique()
    target = question_id + num_questions_per_template
    while question_id < target:
        airline_idx = random.randint(0, len(airline_list)-1)
        airline = airline_list[airline_idx]
        sub_table = data.loc[(data["Airline"] == airline)]

        origin_list = sub_table["Origin"].unique()
        origin_idx = random.randint(0, len(origin_list)-1)
        origin = origin_list[origin_idx]
        sub_table = sub_table.loc[(sub_table["Origin"] == origin)]

        dest_list = sub_table["Dest"].unique()
        dest_idx = random.randint(0, len(dest_list)-1)
        dest = dest_list[dest_idx]
        sub_table = sub_table.loc[(sub_table["Dest"] == dest)]
        if len(sub_table) != 0:
            num_airlines = len(sub_table["Flight_Number_Marketing_Airline"].unique())
            question = "How many flights from {} to {} host by {}?".format(origin, dest, airline)
            answer = num_airlines
            questions.append({"qid": "hard-flight-{:0>4d}".format(question_id), "question":question, "answer":answer})
            question_id += 1
    return questions, question_id

def question17_gen(data, num_questions_per_template, questions, question_id):
    number_list = data["Flight_Number_Marketing_Airline"].unique()
    target = question_id + num_questions_per_template
    while question_id < target:
        number_idx = random.randint(0, len(number_list)-1)
        number = number_list[number_idx]
        sub_table = data.loc[(data["Flight_Number_Marketing_Airline"] == number)]
        carrier_list = sub_table["IATA_Code_Marketing_Airline"].unique()
        carrier_idx = random.randint(0, len(carrier_list)-1)
        carrier = carrier_list[carrier_idx]
        sub_table = sub_table.loc[(sub_table["IATA_Code_Marketing_Airline"] == carrier)]
        if len(sub_table) != 0:
            avg_airtime = 0
            num_airtime = 0
            for row_id in range(len(sub_table)):
                if not math.isnan(sub_table.iloc[row_id]["AirTime"]):
                    avg_airtime += sub_table.iloc[row_id]["AirTime"]
                    num_airtime += 1
            if num_airtime != 0:
                avg_airtime = avg_airtime / num_airtime
                question = "What is the average flight time of {}{}?".format(carrier, number)
                answer = "{:.1f} minutes".format(avg_airtime)
                questions.append({"qid": "hard-flight-{:0>4d}".format(question_id), "question":question, "answer":answer})
                question_id += 1
    return questions, question_id

def question18_gen(data, num_questions_per_template, questions, question_id):
    # What is the fastest flight from {origin} to {dest} on {DayofWeek}?
    origin_list = data["Origin"].unique()
    target = question_id + num_questions_per_template
    while question_id < target:
        origin_idx = random.randint(0, len(origin_list)-1)
        origin = origin_list[origin_idx]
        sub_table = data.loc[(data["Origin"] == origin)]

        dest_list = sub_table["Dest"].unique()
        dest_idx = random.randint(0, len(dest_list)-1)
        dest = dest_list[dest_idx]
        sub_table = sub_table.loc[(sub_table["Dest"] == dest)]

        dayofweek_list = sub_table["DayOfWeek"].unique()
        dayofweek_idx = random.randint(0, len(dayofweek_list)-1)
        dayofweek = dayofweek_list[dayofweek_idx]
        sub_table = sub_table.loc[(sub_table["DayOfWeek"] == dayofweek)]
        if len(sub_table) != 0:
            min_airtime = 100000
            for row_id in range(len(sub_table)):
                if sub_table.iloc[row_id]["AirTime"] < min_airtime:
                    min_airtime = sub_table.iloc[row_id]["AirTime"]
                    min_carrier = sub_table.iloc[row_id]["IATA_Code_Marketing_Airline"]
                    min_number = sub_table.iloc[row_id]["Flight_Number_Marketing_Airline"]
            question = "What is the fastest flight from {} to {} on {}?".format(origin, dest, dayofweek)
            answer = "{}{}".format(min_carrier, min_number)
            questions.append({"qid": "hard-flight-{:0>4d}".format(question_id), "question":question, "answer":answer})
            question_id += 1
    return questions, question_id

def question19_gen(data, num_questions_per_template, questions, question_id):
    # What is the average speed of {carrier}{number} from {origin} to {dest}?
    origin_list = data["Origin"].unique()
    target = question_id + num_questions_per_template
    while question_id < target:
        origin_idx = random.randint(0, len(origin_list)-1)
        origin = origin_list[origin_idx]
        sub_table = data.loc[(data["Origin"] == origin)]

        dest_list = sub_table["Dest"].unique()
        dest_idx = random.randint(0, len(dest_list)-1)
        dest = dest_list[dest_idx]
        sub_table = sub_table.loc[(sub_table["Dest"] == dest)]

        # if len(sub_table) != 0:
        number_list = sub_table["Flight_Number_Marketing_Airline"].unique()
        number_idx = random.randint(0, len(number_list)-1)
        number = number_list[number_idx]
        sub_table = sub_table.loc[(sub_table["Flight_Number_Marketing_Airline"] == number)]
        carrier_list = sub_table["IATA_Code_Marketing_Airline"].unique()
        carrier_idx = random.randint(0, len(carrier_list)-1)
        carrier = carrier_list[carrier_idx]
        sub_table = sub_table.loc[(sub_table["IATA_Code_Marketing_Airline"] == carrier)]
        if len(sub_table) != 0:
            question = "What is the average speed of {}{} from {} to {}?".format(carrier, number, origin, dest)
            avg_speed = 0
            num_speed = 0
            for row_id in range(len(sub_table)):
                if not math.isnan(sub_table.iloc[row_id]["AirTime"]):
                    avg_speed += sub_table.iloc[row_id]["Distance"] / sub_table.iloc[row_id]["AirTime"]
                    num_speed += 1
            if num_speed != 0:
                avg_speed = avg_speed / num_speed
                answer = "{:.1f} miles per minute".format(avg_speed)
                questions.append({"qid": "hard-flight-{:0>4d}".format(question_id), "question":question, "answer":answer})
                question_id += 1
    return questions, question_id

def question20_gen(data, num_questions_per_template, questions, question_id):
    # What is the total number of flights operated by {airline} on {date}?
    airline_list = data["Airline"].unique()
    target = question_id + num_questions_per_template
    while question_id < target:
        airline_idx = random.randint(0, len(airline_list)-1)
        airline = airline_list[airline_idx]
        sub_table = data.loc[(data["Airline"] == airline)]

        flightdate_list = sub_table["FlightDate"].unique()
        flightdate_idx = random.randint(0, len(flightdate_list)-1)
        flightdate = flightdate_list[flightdate_idx]
        sub_table = sub_table.loc[(sub_table["FlightDate"] == flightdate)]
        if len(sub_table) != 0:
            question = "What is the total number of flights operated by {} on {}?".format(airline, flightdate)
            answer = str(len(sub_table))
            questions.append({"qid": "hard-flight-{:0>4d}".format(question_id), "question":question, "answer":answer})
            question_id += 1
    return questions, question_id

# Main execution section
start_time = time.time()
file_path = "/<YOUR_OWN_PATH>/ToolQA/data/raw_data/flights/Combined_Flights_2022.csv"
data = pd.read_csv(file_path)
num_questions_per_template = 10
question_id = 0
questions = []

# Execute each question generator
# question template 11
questions, question_id = question11_gen(data, num_questions_per_template, questions, question_id)
end_time = time.time()
print(questions[-10:])
print("Time elapsed for Question 11: {} seconds".format(end_time - start_time))

# question template 12
questions, question_id = question12_gen(data, num_questions_per_template, questions, question_id)
end_time = time.time()
print(questions[-10:])
print("Time elapsed for Question 12: {} seconds".format(end_time - start_time))

# question template 13
questions, question_id = question13_gen(data, num_questions_per_template, questions, question_id)
end_time = time.time()
print(questions[-10:])
print("Time elapsed for Question 13: {} seconds".format(end_time - start_time))

# question template 14
questions, question_id = question14_gen(data, num_questions_per_template, questions, question_id)
end_time = time.time()
print(questions[-10:])
print("Time elapsed for Question 14: {} seconds".format(end_time - start_time))

# question template 15
questions, question_id = question15_gen(data, num_questions_per_template, questions, question_id)
end_time = time.time()
print(questions[-10:])
print("Time elapsed for Question 15: {} seconds".format(end_time - start_time))

# question template 16
questions, question_id = question16_gen(data, num_questions_per_template, questions, question_id)
end_time = time.time()
print(questions[-10:])
print("Time elapsed for Question 16: {} seconds".format(end_time - start_time))

# question template 17
questions, question_id = question17_gen(data, num_questions_per_template, questions, question_id)
end_time = time.time()
print(questions[-10:])
print("Time elapsed for Question 17: {} seconds".format(end_time - start_time))

# question template 18
questions, question_id = question18_gen(data, num_questions_per_template, questions, question_id)
end_time = time.time()
print(questions[-10:])
print("Time elapsed for Question 18: {} seconds".format(end_time - start_time))

# question template 19
questions, question_id = question19_gen(data, num_questions_per_template, questions, question_id)
end_time = time.time()
print(questions[-10:])
print("Time elapsed for Question 19: {} seconds".format(end_time - start_time))

# question template 20
questions, question_id = question20_gen(data, num_questions_per_template, questions, question_id)
end_time = time.time()
print(questions[-10:])
print("Time elapsed for Question 20: {} seconds".format(end_time - start_time))

# Write results to JSONL file
with jsonlines.open('/<YOUR_OWN_PATH>/ToolQA/data/questions/hard/flight-hard.jsonl', mode='w') as writer:
    for row in questions:
        writer.write(row)
