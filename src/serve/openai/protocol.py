

import time
from typing import Any, Dict, List, Literal, Optional, Union

from pydantic import BaseModel, Field

class UpdateParamsRequest(BaseModel):
    """Update weights request."""
    serialized_named_tensors: Union[str, List[str], Dict]
    finished: bool = False