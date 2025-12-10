import asyncio
import os
# The standard and recommended import for the current Gemini SDK is 'google.generativeai'.
# Using "from google import genai" can sometimes point to other libraries or older versions.
import google.generativeai as genai

async def get_user_input(prompt_message):
    """
    Asynchronously gets user input from the console to avoid blocking the program.
    """
    # We run the blocking input() function in a separate thread.
    return await asyncio.to_thread(input, prompt_message)

async def main():
    """
    Main function to configure and run the asynchronous chat.
    """
    # --- 1. Configure your API Key ---
    # It is best practice to set your API key as an environment variable for security.
    # The SDK will automatically find it if you name it 'GEMINI_API_KEY'.
    #
    # To set it in your terminal (for the current session):
    # macOS/Linux: export GEMINI_API_KEY='YOUR_API_KEY'
    # Windows:     set GEMINI_API_KEY=YOUR_API_KEY
    try:
        genai.configure(api_key='AIzaSyDMpFc4hm1g1HjlPVz4CHnr4G9gDtnZ2_c')
    except KeyError:
        print("🛑 Error: 'GEMINI_API_KEY' environment variable not found.")
        print("   Please set the environment variable with your API key.")
        return

    # --- 2. Define the System Instruction ---
    # This instruction guides the model's behavior throughout the conversation.
    system_instruction = "You are an LLM that converts user tasks into structured robot commands. The user input describes a high-level task for a single-arm mobile manipulation robot. Break down the task into an ordered sequence of subtasks and return them as a single string in strict JSON format. The tasks should be exhaustive .The output must always be a string in the form: '{\"steps\": [ {\"navigation\": \"<location>\", \"manipulation\": \"<verb,object,place or action>\"}, ... ]}'. Rules: Each element in 'steps' is a dictionary. 'navigation' refers to the location/object where the robot should move. 'manipulation' must always be in the form 'verb,object,place'. If no object/place applies, use 'verb,location'. Allowed verbs: [open, close, pick, place]. Example: user_input: 'Get the doordash order from the door and put it in the fridge' -> output: '{\"steps\": [ {\"navigation\": \"front door\", \"manipulation\": \"open,front door\"}, {\"navigation\": \"front door\", \"manipulation\": \"pick,doordash bag,ground\"}, {\"navigation\": \"counter top\", \"manipulation\": \"place,doordash bag,table\"}, {\"navigation\": \"refrigerator\", \"manipulation\": \"open,refrigerator\"}, {\"navigation\": \"counter top\", \"manipulation\": \"pick,doordash bag,table\"}, {\"navigation\": \"refrigerator\", \"manipulation\": \"place,doordash bag,refrigerator\"}, {\"navigation\": \"refrigerator\", \"manipulation\": \"close,refrigerator\"} ]}'"

    # --- 3. Initialize the Model ---
    # The Google GenAI SDK is used for building applications with the Gemini API [[10]].
    # We pass the system instruction during model initialization.
    model = genai.GenerativeModel(
        model_name='gemini-2.5-flash',
        system_instruction=system_instruction
    )

    # --- 4. Start the Asynchronous Chat ---
    # This creates a chat session that maintains conversation history.
    chat = model.start_chat(history=[])
    print("🤖 AI chat session started. Type 'exit' or 'quit' to end.")
    print("-" * 20)

    while True:
        # Get user input without blocking the async event loop
        user_prompt = await get_user_input("You: ")

        if user_prompt.lower() in ['exit', 'quit']:
            print("\n🤖 Session ended. Goodbye!")
            break

        if not user_prompt.strip():
            continue

        try:
            # Send the user's message to the model asynchronously
            response = await chat.send_message_async(user_prompt)
            print(f"\nGemini: {response.text}\n")
        except Exception as e:
            print(f"An error occurred: {e}")
            break

if __name__ == "__main__":
    try:
        # Run the main asynchronous function
        asyncio.run(main())
    except KeyboardInterrupt:
        print("\n🛑 Chat interrupted by user.")
