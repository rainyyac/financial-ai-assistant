import os
import requests
from google.genai import types

base_url = "https://servisapi.idealdata.com.tr/api/"

def fetch_data(endpoint: str, params: dict):
    """
    Sends a GET request to the Ideal Data Service API and returns the response.

    The function automatically appends the API key from the environment
    variables, converts boolean parameter values to lowercase strings
    required by the API, executes the request, and returns the parsed JSON
    response. If the request fails, an error message is printed and an error
    dictionary is returned.

    Args:
        endpoint (str): Relative API endpoint to call.
        params (dict): Query parameters to include in the request.

    Returns:
        dict: Parsed JSON response from the API, or an error dictionary if
        the request was unsuccessful.
    """
    url = f"{base_url}{endpoint}"
    params['api_key'] = os.getenv("IDEAL_API_KEY")
    
    for key, value in params.items():
        if isinstance(value, bool):
            params[key] = str(value).lower()

    print(f"--> [SYSTEM] Endpoint: {endpoint}, Parameters: {params}")
    response = requests.get(url, params=params)

    if response.status_code == 200:
        return response.json()
    else:
        print(f"Error: {response.status_code} - {response.text}")
        return {"error": f"API Error: {response.status_code} - {response.text}"}