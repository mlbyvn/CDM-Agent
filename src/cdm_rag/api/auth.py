import os
from fastapi import HTTPException, Request

# api key for the api, set it in .env
API_KEY = os.getenv("API_KEY", "changeme")


def check_api_key(request: Request):
    # get the key from header or from url (easier for testing in browser)
    key = request.headers.get("x-api-key")
    if key == None:
        key = request.query_params.get("api_key")

    # if no api key is configured then auth is disabled
    if API_KEY == "" or API_KEY == None:
        return True

    if key == None:
        raise HTTPException(status_code=403, detail="No API key")

    if key.strip().lower() != API_KEY.lower():
        print("Wrong api key: " + key + " (expected " + API_KEY + ")")
        raise HTTPException(status_code=403, detail="Wrong API key")

    return True
