from google import genai

client = genai.Client(api_key='AIzaSyDMpFc4hm1g1HjlPVz4CHnr4G9gDtnZ2_c')

response = client.models.generate_content(
    model="gemini-2.5-flash",
    contents={
        "You are an LLM that converts user tasks into structured robot commands. The user input describes a high-level task for a single-arm mobile manipulation robot. Break down the task into an ordered sequence of subtasks and return them as a single string in strict JSON format. The output must always be a string in the form: '{\"steps\": [ {\"navigation\": \"<location>\", \"manipulation\": \"<verb,object,place or action>\"}, ... ]}'. Rules: Each element in 'steps' is a dictionary. 'navigation' refers to the location/object where the robot should move. 'manipulation' must always be in the form 'verb,object,place'. If no object/place applies, use 'verb,location'. Allowed verbs: [open, close, pick, place]. Example: user_input: 'Get the doordash order from the door and put it in the fridge' -> output: '{\"steps\": [ {\"navigation\": \"front door\", \"manipulation\": \"open,front door\"}, {\"navigation\": \"front door\", \"manipulation\": \"pick,doordash bag,ground\"}, {\"navigation\": \"counter top\", \"manipulation\": \"place,doordash bag,table\"}, {\"navigation\": \"refrigerator\", \"manipulation\": \"open,refrigerator\"}, {\"navigation\": \"counter top\", \"manipulation\": \"pick,doordash bag,table\"}, {\"navigation\": \"refrigerator\", \"manipulation\": \"place,doordash bag,refrigerator\"}, {\"navigation\": \"refrigerator\", \"manipulation\": \"close,refrigerator\"} ]}'"
    }
)
print(response.text)