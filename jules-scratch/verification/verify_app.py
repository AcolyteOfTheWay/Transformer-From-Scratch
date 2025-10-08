from playwright.sync_api import sync_playwright, expect

def run(playwright):
    browser = playwright.chromium.launch(headless=True)
    page = browser.new_page()

    # Navigate to the Streamlit app
    page.goto("http://localhost:8501")

    # Wait for the main title to ensure the app is loaded
    expect(page.locator("h1")).to_contain_text("Transformer Chatbot")

    # Fill in the prompt
    page.get_by_role("textbox").fill("The sun was setting over the hills")

    # Click the generate button
    page.get_by_role("button", name="Generate Text").click()

    # Wait for the output to appear
    expect(page.locator("h3")).to_contain_text("Generated Text:")

    # Take a screenshot
    page.screenshot(path="jules-scratch/verification/verification.png")

    browser.close()

with sync_playwright() as p:
    run(p)