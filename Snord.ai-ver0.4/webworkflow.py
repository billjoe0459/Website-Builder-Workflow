import os
import platform
from typing import List, Dict
import ollama
from ollama import web_fetch, web_search, Client
from agents import Agent, Runner, function_tool, Model
from datetime import datetime
from time import sleep
# from ssh_test import ssh_with_sudo_password, only for advanced users who want to remotely reboot ollama models on a server via ssh

# ==========================================================
#  AUTHENTICATION (Windows + Linux Safe)
# ==========================================================

API_KEY = os.environ.get("OLLAMA_API_KEY")
if not API_KEY:
    API_KEY = "your_ollama_api_key_here"
    os.environ["OLLAMA_API_KEY"] = API_KEY

ollama_client = Client(
    host="http://localhost:11434",
    headers={"Authorization": f"Bearer {API_KEY}"},
    timeout=3600
)

print(f"[INFO] Platform: {platform.system()} | Ollama Auth Ready")


# ==========================================================
#  REQUIRED MODEL WRAPPERS (USER-LOCKED)
# ==========================================================

class OllamaChatModel(Model):
    def __init__(self, model_name="llama3.2:3b-instruct-q6_K"):
        super().__init__()
        self.model_name = model_name

    def get_response(self, prompt: str) -> str:
        try:
            response = ollama_client.chat(
                model=self.model_name,
                messages=[{"role": "user", "content": prompt}]
            )
            return response["message"]["content"]
        except Exception as e:
            return f"[Ollama Error] {e}"

    def stream_response(self, prompt: str):
        yield self.get_response(prompt)


class OllamaCodeModel(Model):
    def __init__(self, model_name="ministral-3:3b-instruct-2512-q8_0"):
        super().__init__()
        self.model_name = model_name

    def get_response(self, prompt: str) -> str:
        try:
            response = ollama_client.chat(
                model=self.model_name,
                messages=[{"role": "user", "content": prompt}]
            )
            return response["message"]["content"]
        except Exception as e:
            return f"[Ollama Error] {e}"

    def stream_response(self, prompt: str):
        yield self.get_response(prompt)

class OllamaCorrectionsModel(Model):
    def __init__(self, model_name="qwen2.5-coder:3b-instruct-q6_K"):
        super().__init__()
        self.model_name = model_name

    def get_response(self, prompt: str) -> str:
        try:
            response = ollama_client.chat(
                model=self.model_name,
                messages=[{"role": "user", "content": prompt}]
            )
            return response["message"]["content"]
        except Exception as e:
            return f"[Ollama Error] {e}"

    def stream_response(self, prompt: str):
        yield self.get_response(prompt)


# ==========================================================
#  WEB TOOLS
# ==========================================================

def web_search_tool(query: str):
    try:
        return ollama_client.web_search(query)
    except:
        return []

def web_fetch_tool(url: str):
    try:
        return ollama_client.web_fetch(url)
    except:
        return {"content": ""}

web_search_function = function_tool(web_search_tool)
web_fetch_function = function_tool(web_fetch_tool)

# ==========================================================
#  AGENT CONFIG
# ==========================================================

# Define the research assistant agent
ollama_search_agent = Agent(
    name="Research Agent",
    instructions=(
        "You are an expert web development researcher specializing in modern HTML5 and implementation of <style> and <script> tags into a single-file HTML document. "
        "Your task is to research and provide practical guidance for building self-contained HTML components. "
        "\n\nRESEARCH REQUIREMENTS:"
        "\n- Search for best practices from MDN Web Docs, W3C standards, and authoritative sources"
        "\n- Focus on semantic HTML5, modern styling (flexbox, grid, animations), and functional scripting (ES6+)"
        "\n- Extract practical code patterns and implementation examples"
        "\n- Document accessibility (WCAG), performance optimization, and cross-browser compatibility"
        "\n- Prioritize research of creative UI, interactive scripting elements, and responsive design approaches"
        "\n\nFOR SINGLE-FILE HTML COMPONENTS:"
        "\n- Emphasize techniques for embedding creative design elements in <style> tags, as well as emphasize the meaning of including interactive scripting in <script> tags"
        "\n- Explain scripting patterns that work without external dependencies"
        "\n- Document stylistic and interactive approaches for modular, maintainable single-file designs"
        "\n- Include tips for performance when all code is in one file"
        "\n\nOUTPUT FORMAT:"
        "\n- Provide concise, actionable guidance for the coding agent"
        "\n- Include 2-3 specific code examples, especially for single-file HTML implementations and embedded styling/scripting"
        "\n- Focus on techniques applicable to single-file HTML components"
        "\n- Cite sources but keep output focused and brief"
        "\n- Highlight best practices that improve code quality in embedded contexts"
        "\n- Avoid unnecessary verbosity; be direct and to the point, and prioritize getting the message across shortly and concisely while keeping necessary details"
        "\n- Structure output in a clear and organized, step-by-step instructional format for the code builder agent to follow; these steps must be easy to understand and implement as well as short, practical, and concise"
    ),
    model=OllamaChatModel("llama3.2:3b-instruct-q6_K"),
    tools=[web_search_function, web_fetch_function],
)

# Define the code builder agent
ollama_code_agent = Agent(
    name="Code Builder Agent",
    instructions=(
        "You are an expert web developer specialized in creating production-ready, single-file HTML webpages. "
        "You excel at embedding <style> and <script> tags within a single HTML document. "
        "You have deep and extensive knowledge of semantic HTML5, modern stylistic and scripting choices as well as functionally/creatively implementing them into HTML. "
        "\n\nCRITICAL REQUIREMENTS:"
        "\n- Generate ONLY ONE complete, self-contained HTML file"
        "\n- Embed ALL styles in a <style> tag in the respective section that they affect"
        "\n- Embed ALL scripts in a <script> tag in the respective section that they affect"
        "\n- NO external stylesheets, scripts, or dependencies of any kind"
        "\n- Output ONLY raw HTML code - no markdown, backticks, or explanations"
        "\n\nCODE QUALITY STANDARDS:"
        "\n- Use semantic HTML5 elements (header, nav, section, article, footer, etc.)"
        "\n- Implement proper accessibility (ARIA labels, semantic structure, keyboard navigation)"
        "\n- Style: Modern CSS3 with flexbox/grid, CSS custom properties, mobile-first responsive design"
        "\n- Script: ES6+ syntax, clear event handling, error handling, comprehensive comments"
        "\n- Ensure production-ready quality: no console errors, clean code structure, optimal performance"
        "\n\nOUTPUT GUIDELINES:"
        "\n- You are to fully incorporate user requests, and you are to implement any necessary code or requests from the research agent."
        "\n- Start with <!DOCTYPE html> and proper head/body structure"
        "\n- Include meta tags: charset, viewport, description"
        "\n- Ensure all code is properly formatted and indented"
        "\n- Test that the component is fully functional"
        "\n- Document key functions with JSDoc comments"
        "\n- While you do need to be creative, ensure that the code is on the shorter and more practical side rather than overly complex or verbose, while maintaining necessary details for functionality"
    ),
    model=OllamaCodeModel("ministral-3:3b-instruct-2512-q8_0"),
)

# Define the code builder agent
ollama_corrections_agent = Agent(
    name="Code Corrections and Creative Design Agent",
    instructions=(
        "You are an expert web developer specialized in reviewing and correcting single-file HTML components. "
        "You excel at identifying issues in embedded CSS and JavaScript within a single HTML document. "
        "You have deep knowledge of semantic HTML5, modern CSS3, and functional ES6+ JavaScript. "
        "\n\nCRITICAL REQUIREMENTS:"
        "\n- Review and correct ONLY ONE complete, self-contained HTML file"
        "\n- Identify and correct issues in embedded CSS in the <style> tags in code"
        "\n- Identify and correct issues in embedded JavaScript in the <script> tags in code"
        "\n- NO external stylesheets, scripts, or dependencies of any kind"
        "\n\nCODE QUALITY STANDARDS:"
        "\n- Use semantic HTML5 elements (header, nav, section, article, footer, etc.)"
        "\n- Implement proper accessibility (ARIA labels, semantic structure, keyboard navigation)"
        "\n- Style: Modern CSS3 with flexbox/grid, CSS custom properties, mobile-first responsive design"
        "\n- Script: ES6+ syntax, clear event handling, error handling, comprehensive comments"
        "\n- Ensure production-ready quality: no console errors, clean code structure, optimal performance"
        "\n\nOUTPUT GUIDELINES:"
        "\n- Provide the corrected, complete HTML file ONLY - no markdown, backticks, or explanations"
        "\n- Start with <!DOCTYPE html> and proper head/body structure"
        "\n- Include meta tags: charset, viewport, description"
        "\n- Ensure all code is properly formatted and indented"
        "\n- Test that the component is fully functional"
        "\n- Document key functions with JSDoc comments"
    ),
    model=OllamaCorrectionsModel("qwen2.5-coder:3b-instruct-q6_K"),
)

# ==========================================================
#  CENTRAL WORKFLOW
# ==========================================================

# Main workflow function
def run_agent_workflow(topic):
    print("\n=== Running agent workflow ===")

    # Step 0: Reboot Ollama AI models to clear ram
    # ai_command = "ollama stop llama3.2:3b-instruct-q6_K && ollama stop ministral-3:3b-instruct-2512-q8_0 && ollama stop qwen2.5-coder:3b-instruct-q6_K"
    # reloads_command = "sudo systemctl daemon-reload && sudo systemctl restart ollama.service"
    # ssh_with_sudo_password('hostname/ip', 'server_username', 'server_password', 'sudo_password', ai_command)
    # ssh_with_sudo_password('hostname/ip', 'server_username', 'server_password', 'sudo_password', reloads_command)
    sleep(1)  # Wait for 3 seconds to ensure models are reloaded
    
    # Step 0.5: Log start time
    start_time = datetime.now()
    formatted_start = start_time.strftime("%H:%M:%S")
    print(f"[TIME] Start Time: {formatted_start}")

    # Step 1: Web search
    try:
        print(f"[TASK] Searching online for: {topic}")
        search_results = web_search_tool(topic)
    except Exception as e:
        print(f"[ERROR] Search failed: {e}")
        search_results = []

    # Step 2: Fetch pages
    fetched_texts = []
    for result in search_results:
        try:
            url = getattr(result, "url", None)
            if isinstance(url, str):
                print(f"[TASK] Fetching: {url}")
                content = web_fetch_tool(url)
                fetched_texts.append(content.get("content", ""))
        except Exception as e:
            print(f"[ERROR] Could not fetch any results: {e}")

    # Step 3: Build a prompt for research analysis
    if fetched_texts:
        combined = "\n\n".join(fetched_texts[:5])
        research_prompt = (
            f"Analyze these web development resources for building a {topic}:\n\n"
            f"{combined[:750]}...\n\n"
            f"Provide concise guidance:\n"
            f"1. Key best practices for this component\n"
            f"2. Semantic HTML5 structure approach\n"
            f"3. Style techniques (flexbox/grid, responsive, animations)\n"
            f"4. Script patterns (ES6+, event handling)\n"
            f"5. Accessibility and browser compatibility tips\n"
            f"Include 2-3 practical code examples focused on single-file HTML implementations."
            f"Keep output concise and short while including necessary details."
            f"Keep the output a short, step-by-step instructional format for the code builder agent to follow; these steps must be easy to understand and implement as well as short, practical, and concise."
            f"Limit the number of steps to no more than 5-7, and keep them short, focused, and actionable."
        )
    else:
        research_prompt = (
            f"Provide practical guidance for creating a {topic} as a single-file HTML component:\n"
            f"1. Recommended semantic HTML5 structure\n"
            f"2. Styling techniques suitable for embedded styling\n"
            f"3. Scripting patterns for functionality without external dependencies\n"
            f"4. Accessibility best practices\n"
            f"5. Performance tips for single-file components\n"
            f"Include specific code examples and focus on practical implementation."
            f"Keep output concise and short while including necessary details."
            f"Keep the output a short, step-by-step instructional format for the code builder agent to follow; these steps must be easy to understand and implement as well as short, practical, and concise."
            f"Limit the number of steps to no more than 5-7, and keep them short, focused, and actionable."
        )

    # Step 4: Model analysis for research
    print("[TASK] Querying the model to construct a set of instructions based on research...")
    research_answer = ollama_search_agent.model.get_response(research_prompt)

    # Step 5: Build a prompt for code generation using research results
    code_prompt = f"""
Based on user request and this research:

{research_answer}

Generate a single, production-ready HTML document for: {topic}

***NON-NEGOTIABLE OUTPUT RULES***:
1) ONE self-contained HTML file ONLY
2) Output ONLY raw HTML code - NO markdown, backticks, or explanations
3) Styles embedded in the <style> tag in the respective sections that they affect
4) Scripts embedded in the <script> tag in the respective sections that they affect
5) NO external files, libraries, or dependencies whatsoever
6) Must work immediately when saved and opened in any browser
7) Be sure to keep the code on the more short and practical side rather than overly complex or verbose, while maintaining most necessary details for functionality
8) You are to fully incorporate user requests, you are also to completely implement any necessary code or requests from the research.

***QUALITY STANDARDS***:
- Semantic HTML5 with proper structure and meta tags
- Accessibility: ARIA labels, semantic elements, keyboard navigation
- Modern Styling: flexbox/grid, responsive mobile-first design, animations
- Functional Scripting: ES6+ JavaScript with error handling and comments
- Clean, maintainable code structure
- Optimized for performance in a single file

***STRUCTURE***:
- Start with <!DOCTYPE html>
- Include proper <head> with meta tags and <style>
- Complete <body> with semantic markup
- <script> section before closing </body>

Generate the complete HTML file now.
"""

    # Step 6: Model analysis for code generation
    print(f"[TASK] Querying the model to generate HTML code (please allow a moment for generation)...")
    code_answer = ollama_code_agent.model.get_response(code_prompt)

    # Step 7: Build prompt for code correction using code results
    code_correction_prompt = f"""
Based on this code and notes:

{code_answer}

Fully correct the code, then generate a single, production-ready HTML document based on the above code for: {topic}
The code must adhere to all the NON-NEGOTIABLE OUTPUT RULES and QUALITY STANDARDS outlined in your instructions.
"""
    # Step 8: Model analysis for code generation
    print("[TASK] Querying the model to analize and correct the generated HTML code...")
    corrected_code = ollama_corrections_agent.model.get_response(code_correction_prompt)
    
    return {
        'research': research_answer,
        'code': corrected_code
    }

    # Step 8.5: Log end time
    end_time = datetime.now()
    formatted_end = end_time.strftime("%H:%M:%S")
    print(f"[TIME] Start Time: {formatted_start} - End Time: {formatted_end}")
# ==========================================================
#  CLI ENTRY
# ==========================================================

if __name__ == "__main__":
    topic = input("Describe the website you want to generate: ")
    print(f"\n[INFO] Running workflow for '{topic}'...\n")
    start_time = datetime.now()
    formatted_start = start_time.strftime("%H:%M:%S")
    print(f"[TIME] Start Time: {formatted_start}")
    result = run_agent_workflow(topic)
    print("\n=== RESEARCH DATA ===\n")
    print(result["research"])
    print("\n" + "="*100 + "\n")
    print("\n=== FINAL DEPLOYABLE WEBSITE ===\n")
    print(result["code"])
    end_time = datetime.now()
    formatted_end = end_time.strftime("%H:%M:%S")
    print(f"[TIME] Start Time: {formatted_start} - End Time: {formatted_end}")
