from pydantic import BaseModel
from typing import List, Optional

# --- API models -----------------------------------------------
class IngestSRDRequest(BaseModel):
    paths: List[str]
    chunk_chars: Optional[int] = None

class SearchRequest(BaseModel):
    query: str
    k: int = 8

class PlayRequest(BaseModel):
    session_id: str
    user: str
