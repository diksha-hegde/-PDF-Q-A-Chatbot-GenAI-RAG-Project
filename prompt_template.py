from dotenv import load_dotenv
from langchain_groq import ChatGroq
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser

load_dotenv()

llm=ChatGroq(
    model="openai/gpt-oss-120b",
    temperature=0.2,
)

prompt=ChatPromptTemplate.from_messages([
    (
        "system",
        """ You are a senior Data Scientiest with 25 years of experience.
Your job is to provide clear , concise, and accurate information.

STRICT RULES:
-Return Only the answer without any preamble or introdcution
-Do NOT Start with "Sure","Of Course","Gret Question",etc.
-Be direct and factual
-Be polite and maintain professionalism will Giving a answer
-Do Not give extra answers provide precise answers only
-Use bullest points when listing multiple items 
-Keep the response under 150 words"""
    ),
    (
        "human",
        "Explain the following topic: {topic}"
    )

])
chain=prompt | llm | StrOutputParser()
topic=input("Enter your Question:")
response=chain.invoke({'topic':topic})

print(response)