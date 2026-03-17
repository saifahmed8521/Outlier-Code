from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field
from typing import Optional, List, Dict, Any, Literal
from langchain_openai import ChatOpenAI
from dotenv import load_dotenv
from rapidfuzz import process,fuzz
import pandas as pd

load_dotenv()

app = FastAPI(title="Conversational Real Estate Search API")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

DF_PATH = "rand_cities_data.csv"
try:
    df = pd.read_csv(DF_PATH)
except FileNotFoundError:
    raise RuntimeError(f"CSV file not found at path: {DF_PATH}")

for col in ["location", "property_type", "property_status", "developer_name", "city","name"]:
    if col in df.columns:
        df[col] = df[col].astype(str).str.lower()


class ResidentialDetails(BaseModel):
    sub_type: Optional[Literal["plot", "villa", "apartment"]] = None
    bhk: Optional[float] = None

class CommercialDetails(BaseModel):
    sub_type: Optional[Literal["shop", "office space"]] = None

class PropertyQuery(BaseModel):
    name: Optional[str] = None
    area: Optional[float] = None
    bhk: Optional[float] = None
    location: Optional[str] = None
    city: Optional[str] = None  
    budget: Optional[int] = None
    property_type: Literal["residential", "commercial"]
    residential_details: Optional[ResidentialDetails] = Field(default_factory=ResidentialDetails)
    commercial_details: Optional[CommercialDetails] = None
    availability_status: Optional[Literal["ready to move", "under construction", "new launch"]] = None
    developed_by: Optional[str] = None

model = ChatOpenAI(model="gpt-4.1-nano-2025-04-14", temperature=0.2)
structured_model = model.with_structured_output(PropertyQuery)

class ConversationalInput(BaseModel):
    session_id: str
    user_input: str
    previous_state: Optional[PropertyQuery] = None

conversation_history: Dict[str, PropertyQuery] = {}


def is_invalid_query(text: str) -> bool:
    invalid_keywords = ["shoes", "iphone", "laptop", "nike", "shirt", "t-shirt"]
    return any(word in text.lower() for word in invalid_keywords)


def fuzzy_filter(df, column, value, threshold=70):
    if not value or column not in df.columns:
        return df
    try:
        scores = df[column].fillna("").apply(lambda x: fuzz.token_sort_ratio(str(value).lower(), str(x).lower()))
        filtered_df = df[scores >= threshold]
        return filtered_df
    except Exception as e:
        print(f"Fuzzy filter error on column '{column}': {e}")
        return df

#Filters
def apply_filters(df, query: PropertyQuery, relax_filters=[]):

    temp_df = df.copy()

    if query.bhk and "bhk" not in relax_filters:
        temp_df = temp_df[temp_df["bhk"] == query.bhk]

    if query.area and "area" not in relax_filters:
        temp_df = temp_df[temp_df["area"] >= query.area]

    if query.budget and "budget" not in relax_filters:
        temp_df = temp_df[temp_df["display_price"] <= query.budget + 200000]

    if query.property_type and "type" not in relax_filters:
        temp_df = temp_df[temp_df["property_type"].str.lower() == query.property_type.lower()]

    def filter_text(df, column, value, threshold=90):
        if not value or column not in df.columns:
            return df
        exact_df = df[df[column].str.lower().str.strip() == value.lower().strip()]
        if not exact_df.empty:
            return exact_df
        scores = df[column].fillna("").apply(lambda x: fuzz.token_sort_ratio(value.lower(), str(x).lower()))
        filtered_df = df[scores >= threshold]
        return filtered_df

    if query.location and "location" not in relax_filters:
        temp_df = filter_text(temp_df, "location", query.location, threshold=85)

    if query.city and "city" not in relax_filters:
        temp_df = filter_text(temp_df, "city", query.city, threshold=90)

    if query.developed_by and "developer_name" not in relax_filters:
        temp_df = filter_text(temp_df, "developer_name", query.developed_by, threshold=90)

    if query.availability_status and "status" not in relax_filters:
        temp_df = filter_text(temp_df, "property_status", query.availability_status, threshold=95)
    
    if query.name and "name" not in relax_filters:
        temp_df = filter_text(temp_df, "name", query.name, threshold=85)

    return temp_df

#Api Hit End Point
@app.post("/chat-search", response_model=List[Dict[str, Any]])
def conversational_search(input: ConversationalInput):
    try:
        if is_invalid_query(input.user_input):
            raise HTTPException(status_code=400, detail="Invalid query: unrelated to real estate.")

        prev_state = PropertyQuery(property_type="residential")

        parsed_query: PropertyQuery = structured_model.invoke(f"""
        You are a real estate assistant for the general public.
        Users might make typos or use vague terms — correct them and only extract relevant fields.

        Correct misspellings and update only the fields that the user explicitly mentioned.

        Current state:
        {prev_state.model_dump_json(indent=2, exclude_none=False)}

        User said:
        \"{input.user_input}\"

        Rules:
        - Budget is in INR.
        - Location can be either a city or a locality.
        - If user input has both a locality/road/area and a city, 
          assign the smaller area name to "location" 
          and the larger region name to "city" in city there should always an state/UT name. 
          Example: "Tonk Road Jaipur" → location="Tonk Road", city="Jaipur".
          city are : Delhi, Mumbai, Bangalore, Hyderabad, Chennai, Kolkata, Pune, Ahmedabad, Jaipur, Lucknow
        - Only use residential sub_type if user mentions apartment, plot, or villa.
        - Availability status:
            * Map phrases like "ready", "possession now", → "ready to move"
            "under construction", "ongoing project" → "under construction"
            "new launch", "just started" → "new launch"
        - every column is in lowercase
        """)

        result = apply_filters(df, parsed_query, relaxed_filters=[])
        if not result.empty:
            return result.to_dict(orient="records")

        result = apply_filters(df, parsed_query, relax_filters=["location"])
        if not result.empty:
            return result.to_dict(orient="records")

        raise HTTPException(status_code=200, detail="No match found.")

    except HTTPException as he:
        raise he
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

#Delete End Point
@app.delete("/reset-history/{session_id}")
def reset_conversation_history(session_id: str):
    if session_id in conversation_history:
        del conversation_history[session_id]
        return {"message": f"History reset for session '{session_id}'"}
    else:
        raise HTTPException(status_code=404, detail="Session ID not found.")