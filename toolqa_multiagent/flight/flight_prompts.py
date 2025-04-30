from langchain.prompts import PromptTemplate

FLIGHT_INSTRUCTION = """Solve a question answering task with interleaving Thought, Action, Observation steps. 
Thought can reason about the current situation, and Action can be one of the following:"
(1)LoadDB[DBName], which loads the database DBName which will be flight.
(13) Finish[answer], which returns the answer and finishes the task.
You may take as many steps as necessary.
Here are some examples:
{examples}
(END OF EXAMPLES)
Question: {question}{scratchpad}"""

flight_react_agent_prompt = PromptTemplate(
                        input_variables=["examples", "question", "scratchpad"],
                        template = FLIGHT_INSTRUCTION,
                        )

