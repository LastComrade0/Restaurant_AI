import os
import json
from dotenv import load_dotenv
from openai import OpenAI
from exa_py import Exa
from pydantic import BaseModel, Field
from typing import Dict, List, Optional

# Load environment variables from .env file
load_dotenv()

# Initialize clients
# Make sure OPENAI_API_KEY is defined in your .env file
# e.g., OPENAI_API_KEY=sk-proj-...
openai_client = OpenAI()

# Initialize Exa client
exa_api_key = os.getenv("Exa_api", "4b90624d-55ca-46b2-8218-6b72fe2eb860")
exa = Exa(api_key=exa_api_key)

# ---------------------------------------------------------
# Define the Pydantic models for OpenAI's structured output
# ---------------------------------------------------------

class SchemaProperty(BaseModel):
    type: str = Field(description="The JSON data type, e.g., 'string', 'number', 'boolean', 'array'.")
    description: Optional[str] = Field(None, description="Description of the property to extract.")

class OutputSchema(BaseModel):
    type: str = Field(default="object", description="Must be 'object'")
    properties: Dict[str, SchemaProperty] = Field(description="Dictionary of properties for the schema")
    required: List[str] = Field(description="List of required property names")

class AgentSearchPlan(BaseModel):
    search_query: str = Field(description="The optimized search phrase to feed into Exa search. Should be a specific statement or question based on the user's prompt.")
    output_schema: OutputSchema = Field(description="The JSON output schema describing exactly what data to extract based on the user's intent.")

# ---------------------------------------------------------
# Main Agent Function
# ---------------------------------------------------------

def deduplicate_results(results_list: list) -> list:
    if not results_list or len(results_list) <= 1:
        return results_list
        
    print(f"Agent is deduplicating {len(results_list)} results to remove exact duplicates...")
    
    # Prepare payload for LLM
    items_to_check = []
    for i, item in enumerate(results_list):
        data = getattr(item, 'extracted_data', None) or {}
        title = getattr(item, 'title', '')
        items_to_check.append({
            "index": i,
            "title": title,
            "extracted_data": data
        })
        
    try:
        response = openai_client.chat.completions.create(
            model="gpt-4o-mini",
            messages=[
                {
                    "role": "system",
                    "content": (
                        "You are a helpful assistant. You will be given a JSON list of restaurant search results. "
                        "Your task is to identify and remove duplicates (results that refer to the exact same restaurant, even if from different websites or URLs). "
                        "Return a JSON object with a single key 'unique_indices' containing a list of integer indices (0-based) of the unique restaurants to keep. "
                        "If multiple entries refer to the same restaurant, keep the index of the one with the most complete 'extracted_data'."
                    )
                },
                {
                    "role": "user",
                    "content": json.dumps(items_to_check)
                }
            ],
            response_format={"type": "json_object"}
        )
        
        parsed = json.loads(response.choices[0].message.content)
        unique_indices = parsed.get("unique_indices", [])
        
        if not unique_indices:
            return results_list
            
        # Ensure indices are valid and sort them to maintain original relative ordering
        valid_indices = sorted([i for i in unique_indices if isinstance(i, int) and 0 <= i < len(results_list)])
        deduped = [results_list[i] for i in valid_indices]
        print(f"Deduplication complete. Kept {len(deduped)} unique restaurants.")
        return deduped
    except Exception as e:
        print(f"Deduplication failed: {e}")
        return results_list

def execute_agent_search(user_prompt: str, num_results: int = 30):
    print(f"\n[USER PROMPT]: '{user_prompt}' (Requesting up to {num_results} results)")
    print("Agent is analyzing the prompt and generating a search plan...")
    
    # 1. Use an LLM to generate the search text and output schema dynamically
    try:
        response = openai_client.chat.completions.create(
            model="gpt-4o",
            messages=[
                {
                    "role": "system",
                    "content": (
                        "You are an intelligent Restaurant Search Agent. "
                        "Your job is to take a user's natural language request about finding restaurants, "
                        "create an optimized search query for Exa search, "
                        "and generate a strictly structured JSON Schema to extract the exact data the user is looking for (like restaurant name, address, hours, cuisine, ratings, etc.).\n\n"
                        "You MUST respond with a valid JSON object containing exactly two keys:\n"
                        "- 'search_query': a string with the optimized search phrase (e.g., 'asian restaurants open after 10pm near times square')\n"
                        "- 'output_schema': a JSON schema object describing what data to extract. "
                        "This output_schema must have 'type': 'object', a 'properties' dictionary where each key has a 'type' (e.g. 'string', 'number') and an optional 'description', and a 'required' array listing required keys."
                    )
                },
                {
                    "role": "user",
                    "content": user_prompt
                }
            ],
            response_format={"type": "json_object"}
        )
        
        plan_dict = json.loads(response.choices[0].message.content)
        search_query = plan_dict.get("search_query")
        exa_schema = plan_dict.get("output_schema")
        
    except Exception as e:
        print(f"Error during OpenAI LLM parsing: {e}")
        return None
    
    print("\n--- Agent Generated Plan ---")
    print(f"Search Query : {search_query}")
    print(f"Output Schema:\n{json.dumps(exa_schema, indent=2)}")
    print("----------------------------\n")
    
    # 2. Execute the Exa deep search using the dynamically generated properties
    print(f"Executing Exa deep search for {num_results} results...\n")
    try:
        result = exa.search(
            search_query,
            type="deep",
            output_schema=exa_schema,
            num_results=num_results
        )
        
        if hasattr(result, 'results'):
            result.results = deduplicate_results(result.results)
            
        return result
    except Exception as e:
        print(f"Error during Exa search execution: {e}")
        return None

# ---------------------------------------------------------
# Testing the Agent
# ---------------------------------------------------------

if __name__ == "__main__":
    # Feel free to add more sample user prompts here
    sample_prompts = [
        "what restaurant opens after 10pm in san francisco?",
    ]
    
    for prompt in sample_prompts:
        res = execute_agent_search(prompt)
        
        if res and hasattr(res, 'results'):
            print("--- Search Results ---")
            for item in res.results:
                print(f"Title: {item.title}")
                print(f"URL: {item.url}")
                
                # Exa maps the output of the schema to 'extracted_data' or 'summary' or similar properties
                if hasattr(item, 'extracted_data') and item.extracted_data:
                    print(f"Extracted Data: {json.dumps(item.extracted_data, indent=2)}")
                elif hasattr(item, 'text'):
                    print(f"Text snippet: {item.text}")
                print("-")
        print("="*60)
