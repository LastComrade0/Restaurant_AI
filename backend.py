from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from fastapi.responses import FileResponse
from pydantic import BaseModel
import os

# Import the existing function from agent.py
from agent import execute_agent_search

app = FastAPI(title="Restaurant Search Agent API")

# Allow CORS so the frontend can easily communicate with the backend
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

class SearchRequest(BaseModel):
    prompt: str
    num_results: int = 30

@app.post("/api/search")
def search(req: SearchRequest):
    # Call the agent script we built previously
    res = execute_agent_search(req.prompt, num_results=req.num_results)
    
    if not res:
        raise HTTPException(status_code=500, detail="Search failed or no results found")
    
    # Serialize the results into a clean JSON structure for the frontend
    results = []
    if hasattr(res, 'results'):
        for item in res.results:
            results.append({
                "title": getattr(item, 'title', 'No Title'),
                "url": getattr(item, 'url', ''),
                "extracted_data": getattr(item, 'extracted_data', None),
                "text": getattr(item, 'text', '')
            })
            
    return {"results": results}

# Ensure the frontend directory exists and mount it for static file serving
os.makedirs("frontend", exist_ok=True)
app.mount("/static", StaticFiles(directory="frontend"), name="static")

@app.get("/")
def read_index():
    # Serve the main HTML file
    return FileResponse("frontend/index.html")

if __name__ == "__main__":
    import uvicorn
    # Start the server on port 8000
    uvicorn.run("backend:app", host="0.0.0.0", port=8000, reload=True)
