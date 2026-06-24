import gradio as gr
from groq import Groq
client = Groq()
def respond(message, history, system_prompt, temperature):
    messages = [{"role": "system", "content": system_prompt}]
    for turn in history:
        messages.append({"role": turn["role"], "content": turn["content"]})
    messages.append({"role": "user", "content": message})
    
    stream = client.chat.completions.create(
        model="llama-3.1-8b-instant",  
        messages=messages,
        temperature=temperature,      
        stream=True
    )
    partial_message = ""
    for chunk in stream:
        if chunk.choices[0].delta.content is not None:
            partial_message += chunk.choices[0].delta.content
            yield partial_message

additional_controls = [
    gr.Textbox(
        value="You are a helpful, precise, and friendly AI assistant.",
        label="System Prompt",
        placeholder="Define the bot's persona here...",
        lines=3
    ),
    gr.Slider(
        minimum=0.0,
        maximum=2.0,
        value=0.7,
        step=0.1,
        label="Temperature",
        info="Lower values are predictable; higher values are more creative."
    )
]

demo = gr.ChatInterface(
    fn=respond,
    type="messages",
    title="Customizable Groq AI Chatbot",
    description="Adjust the system prompt and temperature below to dynamically alter the Groq bot's personality.",
    additional_inputs=additional_controls
)

if __name__ == "__main__":
    demo.launch(debug=True)
