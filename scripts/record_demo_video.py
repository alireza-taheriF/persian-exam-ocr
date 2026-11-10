import asyncio
import os
import shutil
import subprocess
from pathlib import Path
from playwright.async_api import async_playwright

async def main():
    video_dir = Path("/Users/alireza/exam-ocr/outputs/videos")
    video_dir.mkdir(parents=True, exist_ok=True)
    final_output = Path("/Users/alireza/exam-ocr/outputs/exam_ocr_workflow_demo.mp4")

    test_file = Path("/Users/alireza/exam-ocr/test_fixtures/sample_exam.png")
    if not test_file.exists():
        raise FileNotFoundError(f"Test file not found: {test_file}")

    async with async_playwright() as p:
        browser = await p.chromium.launch(headless=True)
        context = await browser.new_context(
            record_video_dir=str(video_dir),
            record_video_size={"width": 1280, "height": 720},
            viewport={"width": 1280, "height": 720}
        )
        page = await context.new_page()

        page.on("console", lambda msg: print(f"[Browser Console] {msg.type}: {msg.text}"))
        page.on("pageerror", lambda err: print(f"[Browser Error] {err}"))

        print("1. Opening app at http://127.0.0.1:8000/...")
        await page.goto("http://127.0.0.1:8000/", wait_until="networkidle")
        await asyncio.sleep(2)

        print("2. Uploading handwritten exam sheet...")
        file_input = page.locator("#file-input")
        await file_input.set_input_files(str(test_file))
        await page.evaluate("() => { const el = document.getElementById('file-input'); el.dispatchEvent(new Event('change', { bubbles: true })); }")
        await asyncio.sleep(2)

        print("3. Submitting OCR extraction...")
        upload_btn = page.locator("#upload-btn")
        await upload_btn.click()

        print("4. Waiting for OCR results and editor to appear...")
        # Wait for result container or error
        await page.wait_for_selector(".result.visible", timeout=420000)
        await asyncio.sleep(2)

        print("5. Simulating user interactive editing of extracted text...")
        textarea = page.locator("#editor-textarea")
        current_text = await textarea.input_value()
        print(f"Initial extracted text length: {len(current_text)} characters")

        # Simulate user correcting a word
        correction_addition = "\n[ویرایش‌شده توسط مصحح: بازبینی و تایید پاسخنامه سوال ۱ با نمره کامل]"
        await textarea.type(correction_addition, delay=50)
        await asyncio.sleep(2)

        print("6. Clicking Save & Update Word document...")
        save_btn = page.locator("#save-btn")
        await save_btn.click()

        print("7. Waiting for save confirmation...")
        await page.wait_for_selector(".save-alert.visible", timeout=30000)
        await asyncio.sleep(3)

        print("8. Verifying Word download link...")
        download_btn = page.locator("#download-btn-link")
        download_url = await download_btn.get_attribute("href")
        print(f"Download URL ready: {download_url}")
        await asyncio.sleep(2)

        await page.close()
        await context.close()
        await browser.close()

    # Find the recorded video webm file
    webm_files = sorted(video_dir.glob("*.webm"), key=lambda f: f.stat().st_mtime, reverse=True)
    if not webm_files:
        raise RuntimeError("No video file recorded by playwright")
    
    recorded_webm = webm_files[0]
    print(f"Recorded raw video: {recorded_webm}")

    # Convert to MP4 using ffmpeg
    print("Converting to high-quality MP4...")
    subprocess.run([
        "ffmpeg", "-y", "-i", str(recorded_webm),
        "-c:v", "libx264", "-pix_fmt", "yuv420p",
        "-crf", "22", "-preset", "fast",
        str(final_output)
    ], check=True)

    print(f"✅ Final demo video successfully created: {final_output}")
    print(f"File size: {final_output.stat().st_size / 1024 / 1024:.2f} MB")

if __name__ == "__main__":
    asyncio.run(main())
