import os
import json
import sys
import re
from pathlib import Path
from pdf2image import convert_from_path
from paddleocr import PaddleOCR
from PIL import Image
from datetime import datetime
import numpy as np


def initialize_paddleocr():
    """Initialize PaddleOCR with proper parameters"""
    try:
        # Try with the new parameter first
        print("🔧 Attempting to initialize with use_textline_orientation...")
        ocr = PaddleOCR(
            use_textline_orientation=True,  # Updated parameter name
            lang="japan"
        )
        print("✅ PaddleOCR initialized successfully with use_textline_orientation")
        return ocr
    except Exception as e:
        print(f"⚠️  Failed with use_textline_orientation: {e}")

        # Fallback to old parameter name
        try:
            print("🔧 Attempting to initialize with use_angle_cls...")
            ocr = PaddleOCR(
                use_angle_cls=True,  # Old parameter name
                lang="japan"
            )
            print("✅ PaddleOCR initialized successfully with use_angle_cls (with deprecation warning)")
            return ocr
        except Exception as e2:
            print(f"⚠️  Failed with use_angle_cls: {e2}")

            # Last resort - minimal parameters
            try:
                print("🔧 Attempting to initialize with minimal parameters...")
                ocr = PaddleOCR(lang="japan")
                print("✅ PaddleOCR initialized successfully with minimal parameters")
                return ocr
            except Exception as e3:
                print(f"❌ Failed to initialize PaddleOCR with any configuration: {e3}")
                return None


def enhance_image_for_ocr(image):
    """Enhance image quality for better OCR results"""
    try:
        import cv2

        # Convert PIL to OpenCV format
        if isinstance(image, Image.Image):
            img_array = np.array(image)
            # Convert RGB to BGR for OpenCV
            if len(img_array.shape) == 3:
                img_array = cv2.cvtColor(img_array, cv2.COLOR_RGB2BGR)
        else:
            img_array = image

        # Convert to grayscale for better OCR
        if len(img_array.shape) == 3:
            gray = cv2.cvtColor(img_array, cv2.COLOR_BGR2GRAY)
        else:
            gray = img_array

        # Apply image enhancements
        # 1. Increase contrast and brightness
        enhanced = cv2.convertScaleAbs(gray, alpha=1.2, beta=10)

        # 2. Apply Gaussian blur to reduce noise
        blurred = cv2.GaussianBlur(enhanced, (1, 1), 0)

        # 3. Apply sharpening kernel
        kernel = np.array([[-1, -1, -1], [-1, 9, -1], [-1, -1, -1]])
        sharpened = cv2.filter2D(blurred, -1, kernel)

        # 4. Apply threshold for better text clarity
        _, thresh = cv2.threshold(sharpened, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)

        print("🎨 Applied image enhancements: contrast, blur, sharpen, threshold")
        return thresh

    except ImportError:
        print("⚠️  OpenCV not available, using original image")
        if isinstance(image, Image.Image):
            return np.array(image)
        return image
    except Exception as e:
        print(f"⚠️  Enhancement failed: {e}, using original image")
        if isinstance(image, Image.Image):
            return np.array(image)
        return image


def extract_text_from_image(image, ocr, source_info="", enhance=True):
    """Extract text from a single image using PaddleOCR"""
    try:
        print(f"🔍 Processing image{source_info}...")

        # Convert PIL image to numpy array for PaddleOCR
        if isinstance(image, Image.Image):
            img_array = np.array(image)
        else:
            img_array = image

        # Print image info for debugging
        print(f"📊 Image info: shape={img_array.shape}, dtype={img_array.dtype}")

        # Resize large images to prevent memory issues
        original_array = img_array.copy()
        max_dimension = 1500  # Reduce from large sizes to prevent segfaults

        h, w = img_array.shape[:2]
        if w > max_dimension or h > max_dimension:
            import cv2
            scale = min(max_dimension / w, max_dimension / h)
            new_w, new_h = int(w * scale), int(h * scale)
            print(f"📊 Resizing from {w}x{h} to {new_w}x{new_h} to prevent memory issues")
            img_array = cv2.resize(img_array, (new_w, new_h))

        # Apply image enhancement if requested
        if enhance:
            img_array = enhance_image_for_ocr(img_array)
            print(f"📊 Enhanced image: shape={img_array.shape}, dtype={img_array.dtype}")

        # Ensure image is RGB and uint8
        if len(img_array.shape) == 2:  # Grayscale
            img_array = np.stack([img_array] * 3, axis=-1)

        if img_array.dtype != np.uint8:
            img_array = img_array.astype(np.uint8)

        # Perform OCR
        ocr_result = None

        try:
            print("🔧 Running PaddleOCR predict...")
            ocr_result = ocr.predict(img_array)
            print(f"✅ OCR successful!")
        except Exception as e:
            print(f"⚠️  OCR failed: {e}")

            # Try with original unenhanced image if enhancement was used
            if enhance:
                try:
                    print("🔧 Trying with original image...")
                    # Resize original if needed
                    test_img = original_array
                    h, w = test_img.shape[:2]
                    if w > max_dimension or h > max_dimension:
                        import cv2
                        scale = min(max_dimension / w, max_dimension / h)
                        new_w, new_h = int(w * scale), int(h * scale)
                        test_img = cv2.resize(test_img, (new_w, new_h))

                    if len(test_img.shape) == 2:
                        test_img = np.stack([test_img] * 3, axis=-1)
                    if test_img.dtype != np.uint8:
                        test_img = test_img.astype(np.uint8)

                    ocr_result = ocr.predict(test_img)
                    print(f"✅ OCR with original image successful!")
                except Exception as e2:
                    print(f"⚠️  OCR with original failed: {e2}")
                    return []
            else:
                return []

        # Parse the new result format
        extracted_texts = []

        try:
            if ocr_result and len(ocr_result) > 0:
                # New format: list of page dictionaries
                for page_idx, page_result in enumerate(ocr_result):
                    if isinstance(page_result, dict):
                        # Extract text data from the new format
                        rec_texts = page_result.get('rec_texts', [])
                        rec_scores = page_result.get('rec_scores', [])
                        rec_polys = page_result.get('rec_polys', [])

                        print(f"📄 Page {page_idx + 1}: Found {len(rec_texts)} text elements")

                        # Combine texts, scores, and polygons
                        for i in range(len(rec_texts)):
                            try:
                                text = str(rec_texts[i]).strip()
                                confidence = float(rec_scores[i]) if i < len(rec_scores) else 0.0
                                bbox = rec_polys[i].tolist() if i < len(rec_polys) else None

                                # Only include text with reasonable confidence and non-empty content
                                if len(text) > 0 and confidence > 0.1:
                                    extracted_texts.append({
                                        "text": text,
                                        "confidence": confidence,
                                        "bbox": bbox,
                                        "page": page_idx + 1
                                    })
                                    print(
                                        f"   ✅ Text {i + 1}: '{text[:50]}{'...' if len(text) > 50 else ''}' (conf: {confidence:.3f})")
                                elif len(text) == 0:
                                    print(f"   ⏭️  Skipped {i + 1}: empty text")
                                else:
                                    print(f"   ⏭️  Skipped {i + 1}: low confidence ({confidence:.3f})")

                            except Exception as text_error:
                                print(f"   ❌ Error processing text {i + 1}: {text_error}")
                                continue
                    else:
                        print(f"⚠️  Unexpected page result format: {type(page_result)}")
            else:
                print("📝 No OCR results returned")

        except Exception as parse_error:
            print(f"❌ Error parsing OCR results: {parse_error}")
            import traceback
            traceback.print_exc()

        print(f"📝 Successfully extracted {len(extracted_texts)} text elements")

        # If no text found with enhancement, try without enhancement
        if len(extracted_texts) == 0 and enhance:
            print("🔄 No text found with enhancement, trying without...")
            return extract_text_from_image(image, ocr, source_info, enhance=False)

        return extracted_texts

    except Exception as e:
        print(f"❌ Major error in text extraction: {e}")
        import traceback
        traceback.print_exc()
        return []


def extract_text_from_pdf(pdf_path, ocr):
    """Extract text from a PDF using PaddleOCR"""
    try:
        print(f"📖 Converting PDF to images: {pdf_path}")
        # Convert PDF to images with higher DPI for better OCR
        images = convert_from_path(pdf_path, dpi=300)
        print(f"📄 Found {len(images)} pages")

        all_texts = []
        page_results = []

        for i, img in enumerate(images, 1):
            source_info = f" (page {i}/{len(images)})"
            page_texts = extract_text_from_image(img, ocr, source_info)

            page_results.append({
                "page": i,
                "texts": page_texts,
                "text_count": len(page_texts)
            })

            # Add to all texts with page info
            for item in page_texts:
                item["page"] = i
                all_texts.append(item)

        return {
            "success": True,
            "file_type": "pdf",
            "total_pages": len(images),
            "all_texts": all_texts,
            "page_results": page_results,
            "total_text_elements": len(all_texts)
        }

    except Exception as e:
        return {
            "success": False,
            "error": str(e),
            "file_type": "pdf",
            "all_texts": [],
            "page_results": []
        }


def extract_text_from_image_file(image_path, ocr):
    """Extract text from an image file using PaddleOCR"""
    try:
        print(f"🖼️  Loading image: {image_path}")

        # Load image
        img = Image.open(image_path)

        # Convert to RGB if needed
        if img.mode != 'RGB':
            img = img.convert('RGB')

        extracted_texts = extract_text_from_image(img, ocr)

        return {
            "success": True,
            "file_type": "image",
            "total_pages": 1,
            "all_texts": extracted_texts,
            "page_results": [{
                "page": 1,
                "texts": extracted_texts,
                "text_count": len(extracted_texts)
            }],
            "total_text_elements": len(extracted_texts)
        }

    except Exception as e:
        return {
            "success": False,
            "error": str(e),
            "file_type": "image",
            "all_texts": [],
            "page_results": []
        }


def parse_japanese_invoice_advanced(texts):
    """Advanced invoice parsing specifically for Japanese invoices"""

    # Extract text strings from the results
    text_strings = []
    for item in texts:
        if isinstance(item, dict) and "text" in item:
            text_strings.append(item["text"])
        elif isinstance(item, str):
            text_strings.append(item)

    # Join all texts for easier pattern matching
    full_text = " ".join(text_strings)

    invoice_data = {
        "invoice_number": None,
        "invoice_date": None,
        "due_date": None,
        "vendor_name": None,  # The company issuing the invoice
        "total_amount": None,
        "raw_texts": text_strings
    }

    # 1. INVOICE NUMBER PARSING
    invoice_number = extract_invoice_number(text_strings, full_text)
    if invoice_number:
        invoice_data["invoice_number"] = invoice_number

    # 2. INVOICE DATE PARSING
    invoice_date = extract_invoice_date(text_strings, full_text)
    if invoice_date:
        invoice_data["invoice_date"] = invoice_date

    # 3. DUE DATE PARSING
    due_date = extract_due_date(text_strings, full_text)
    if due_date:
        invoice_data["due_date"] = due_date

    # 4. VENDOR NAME PARSING (issuer of invoice)
    vendor_name = extract_vendor_name(text_strings, full_text)
    if vendor_name:
        invoice_data["vendor_name"] = vendor_name

    # 5. TOTAL AMOUNT PARSING
    total_amount = extract_total_amount(text_strings, full_text)
    if total_amount:
        invoice_data["total_amount"] = total_amount

    return invoice_data


def extract_invoice_number(text_strings, full_text):
    """Extract invoice number using multiple patterns"""
    patterns = [
        r'請求書番号[：:\s]*([A-Za-z0-9\-]+)',
        r'請求番号[：:\s]*([A-Za-z0-9\-]+)',
        r'Invoice\s*No[.：:\s]*([A-Za-z0-9\-]+)',
        r'No[.：:\s]*([A-Za-z0-9\-]+)',
        r'番号[：:\s]*([A-Za-z0-9\-]+)'
    ]

    # Try patterns on full text first
    for pattern in patterns:
        match = re.search(pattern, full_text, re.IGNORECASE)
        if match:
            return match.group(1).strip()

    # Try individual text strings
    for text in text_strings:
        for pattern in patterns:
            match = re.search(pattern, text, re.IGNORECASE)
            if match:
                return match.group(1).strip()

        # Check if text starts with common invoice number prefixes
        if re.match(r'^(請求書番号|請求番号)[：:\s]*', text):
            # Extract everything after the prefix
            parts = re.split(r'[：:\s]+', text, 1)
            if len(parts) > 1:
                return parts[1].strip()

    return None


def extract_invoice_date(text_strings, full_text):
    """Extract invoice date using Japanese date patterns"""
    # Try to find date in individual text strings first (more accurate)
    for text in text_strings:
        # Reiwa era (starts from 2019, Reiwa 1 = 2019)
        match = re.search(r'令和(\d+)年(\d+)月(\d+)日', text)
        if match:
            reiwa_year = int(match.group(1))
            month = int(match.group(2))
            day = int(match.group(3))
            western_year = 2018 + reiwa_year  # Reiwa 1 = 2019
            return f"{western_year}年{month:02d}月{day:02d}日"

        # Heisei era (1989-2019, Heisei 1 = 1989)
        match = re.search(r'平成(\d+)年(\d+)月(\d+)日', text)
        if match:
            heisei_year = int(match.group(1))
            month = int(match.group(2))
            day = int(match.group(3))
            western_year = 1988 + heisei_year  # Heisei 1 = 1989
            return f"{western_year}年{month:02d}月{day:02d}日"

        # Western year format
        match = re.search(r'(\d{4})年(\d+)月(\d+)日', text)
        if match:
            return text  # Return as-is since it's already in good format

        # Western date formats
        for pattern in [r'(\d{4})/(\d{1,2})/(\d{1,2})', r'(\d{4})-(\d{1,2})-(\d{1,2})']:
            match = re.search(pattern, text)
            if match:
                year = match.group(1)
                month = int(match.group(2))
                day = int(match.group(3))
                return f"{year}年{month:02d}月{day:02d}日"

    return None


def extract_due_date(text_strings, full_text):
    """Extract due date (payment deadline)"""
    due_date_keywords = [
        r'お支払期限[：:\s]*',
        r'支払期限[：:\s]*',
        r'締切日[：:\s]*',
        r'期限[：:\s]*',
        r'Payment\s*Due[：:\s]*'
    ]

    # Look for due date patterns
    for text in text_strings:
        for keyword in due_date_keywords:
            if re.search(keyword, text, re.IGNORECASE):
                # Extract date part after the keyword
                date_part = re.sub(keyword, '', text, flags=re.IGNORECASE).strip()

                # Try to parse the date part
                parsed_date = parse_date_string(date_part)
                if parsed_date:
                    return parsed_date

                # If can't parse, return the raw text
                if date_part:
                    return date_part

    return None


def extract_vendor_name(text_strings, full_text):
    """Extract vendor name (the company issuing the invoice)"""

    # Look for company name patterns
    company_patterns = [
        r'([^。\n]*株式会社[^。\n]*)',
        r'([^。\n]*有限会社[^。\n]*)',
        r'([^。\n]*合同会社[^。\n]*)',
        r'([^。\n]*Corporation[^。\n]*)',
        r'([^。\n]*Corp[^。\n]*)',
        r'([^。\n]*Inc[^。\n]*)',
        r'([^。\n]*Ltd[^。\n]*)'
    ]

    # Find companies mentioned in the text
    companies = []
    for text in text_strings:
        for pattern in company_patterns:
            matches = re.findall(pattern, text, re.IGNORECASE)
            for match in matches:
                clean_match = match.strip()
                if len(clean_match) > 2:  # Avoid very short matches
                    companies.append(clean_match)

    if not companies:
        return None

    # Determine which is likely the vendor (issuer)
    # Usually the vendor is:
    # 1. Not followed by "御中" (which indicates customer)
    # 2. Often appears in the header/top part of invoice
    # 3. May be associated with contact info

    customer_indicators = ['御中', '様', '殿']
    for company in companies:
        is_customer = False
        for k in range(len(text_strings)):
            text = text_strings[k]
            if company in text:
                # Check in same text
                if any(ind in text and text.index(ind) > text.index(company) for ind in customer_indicators):
                    is_customer = True
                    break
                # Check next text
                if k + 1 < len(text_strings) and any(ind in text_strings[k + 1] for ind in customer_indicators):
                    is_customer = True
                    break
        if not is_customer:
            return company

    # If all companies seem to be customers, return the first one
    return companies[0] if companies else None


def extract_total_amount(text_strings, full_text):
    """Extract total amount from invoice"""

    # Look for total amount indicators
    total_keywords = [
        r'ご請求額[：:\s]*',
        r'合計[：:\s]*',
        r'総額[：:\s]*',
        r'Total[：:\s]*',
        r'請求金額[：:\s]*'
    ]

    # Pattern to match amounts (Japanese format with commas)
    amount_pattern = r'[￥¥]?[\d,]+(?:\.\d+)?'

    # First, look for explicit total amount labels
    for text in text_strings:
        for keyword in total_keywords:
            if re.search(keyword, text, re.IGNORECASE):
                # Extract amount after the keyword
                amount_match = re.search(keyword + r'\s*(' + amount_pattern + ')', text, re.IGNORECASE)
                if amount_match:
                    return clean_amount(amount_match.group(1))

                # If amount is in the same line but separated
                amounts = re.findall(amount_pattern, text)
                if amounts:
                    return clean_amount(amounts[-1])  # Take the last amount found

    # Fallback: Look for standalone large amounts (likely totals), but only those with commas to avoid IDs
    large_amounts = []
    for text in text_strings:
        amounts = re.findall(amount_pattern, text)
        for amount in amounts:
            # Only include amounts with commas (to filter out long numbers like registration IDs)
            if ',' in amount:
                clean = clean_amount(amount)
                if clean and is_substantial_amount(clean):
                    large_amounts.append(clean)

    # Return the largest amount found (likely the total)
    if large_amounts:
        return max(large_amounts, key=lambda x: parse_amount_to_number(x))

    return None


def parse_date_string(date_str):
    """Parse various date string formats"""
    if not date_str:
        return None

    # Remove common Japanese characters and clean up
    date_str = date_str.strip()

    # Try different date patterns
    patterns = [
        (r'令和(\d+)年(\d+)月(\d+)日',
         lambda m: f"{2018 + int(m.group(1))}年{int(m.group(2)):02d}月{int(m.group(3)):02d}日"),
        (r'平成(\d+)年(\d+)月(\d+)日',
         lambda m: f"{1988 + int(m.group(1))}年{int(m.group(2)):02d}月{int(m.group(3)):02d}日"),
        (r'(\d{4})年(\d+)月(\d+)日', lambda m: f"{m.group(1)}年{int(m.group(2)):02d}月{int(m.group(3)):02d}日"),
        (r'(\d{4})/(\d{1,2})/(\d{1,2})', lambda m: f"{m.group(1)}年{int(m.group(2)):02d}月{int(m.group(3)):02d}日"),
        (r'(\d{4})-(\d{1,2})-(\d{1,2})', lambda m: f"{m.group(1)}年{int(m.group(2)):02d}月{int(m.group(3)):02d}日")
    ]

    for pattern, formatter in patterns:
        match = re.search(pattern, date_str)
        if match:
            return formatter(match)

    return date_str  # Return original if can't parse


def clean_amount(amount_str):
    """Clean amount string for better formatting"""
    if not amount_str:
        return None

    # Remove currency symbols and clean up
    clean = re.sub(r'[￥¥]', '', amount_str).strip()

    # Ensure it has proper formatting
    if re.match(r'^\d{1,3}(,\d{3})*(\.\d+)?$', clean):
        return clean

    return amount_str  # Return original if doesn't match expected format


def is_substantial_amount(amount_str):
    """Check if amount is substantial enough to be a total"""
    try:
        # Convert to number for comparison
        num = parse_amount_to_number(amount_str)
        return num >= 1000  # Assuming totals are at least 1000 yen
    except:
        return False


def parse_amount_to_number(amount_str):
    """Convert amount string to number for comparison"""
    if not amount_str:
        return 0

    # Remove commas and currency symbols, convert to float
    clean = re.sub(r'[￥¥,]', '', str(amount_str))
    try:
        return float(clean)
    except:
        return 0


def get_supported_files(directory):
    """Get list of supported files (PDFs and images)"""
    supported_extensions = ['.pdf', '.jpg', '.jpeg', '.png', '.bmp', '.tiff', '.tif']
    files = []

    for file in os.listdir(directory):
        if any(file.lower().endswith(ext) for ext in supported_extensions):
            files.append(file)

    return sorted(files)


def select_files_to_process(files):
    """Let user select which files to process"""
    if not files:
        print("❌ No supported files found!")
        return []

    print(f"\n📂 Found {len(files)} supported file(s):")
    for i, file in enumerate(files, 1):
        file_type = "PDF" if file.lower().endswith('.pdf') else "IMAGE"
        print(f"   {i}. {file} [{file_type}]")

    print(f"\n🎯 Selection options:")
    print(f"   • Enter file numbers (e.g., 1,3,5 or 1-3 or 1 3 5)")
    print(f"   • Enter 'all' to process all files")
    print(f"   • Enter 'q' to quit")

    while True:
        selection = input("\n👉 Your choice: ").strip().lower()

        if selection == 'q':
            return []
        elif selection == 'all':
            return files
        else:
            try:
                selected_files = []

                # Parse different input formats
                if ',' in selection:
                    # Format: 1,2,3
                    indices = [int(x.strip()) for x in selection.split(',')]
                elif '-' in selection and selection.count('-') == 1:
                    # Format: 1-3
                    start, end = map(int, selection.split('-'))
                    indices = list(range(start, end + 1))
                else:
                    # Format: 1 2 3 or just 1
                    indices = [int(x) for x in selection.split()]

                # Validate indices and collect files
                for idx in indices:
                    if 1 <= idx <= len(files):
                        selected_files.append(files[idx - 1])
                    else:
                        print(f"⚠️  Invalid file number: {idx}")

                if selected_files:
                    return selected_files
                else:
                    print("❌ No valid files selected!")

            except ValueError:
                print("❌ Invalid input format! Please try again.")


def process_single_file(file_path, output_dir, ocr):
    """Updated version of process_single_file with improved parsing"""
    print(f"\n{'=' * 60}")
    print(f"🔄 Processing: {file_path}")
    print(f"{'=' * 60}")

    # Determine file type and process accordingly
    file_ext = Path(file_path).suffix.lower()

    if file_ext == '.pdf':
        extraction_result = extract_text_from_pdf(file_path, ocr)
    elif file_ext in ['.jpg', '.jpeg', '.png', '.bmp', '.tiff', '.tif']:
        extraction_result = extract_text_from_image_file(file_path, ocr)
    else:
        print(f"❌ Unsupported file type: {file_ext}")
        return False

    if not extraction_result["success"]:
        print(f"❌ Failed to process {file_path}: {extraction_result['error']}")
        return False

    # Use the improved parser
    invoice_data = parse_japanese_invoice_advanced(extraction_result["all_texts"])

    # Add extraction metadata
    result = {
        "file_name": os.path.basename(file_path),
        "file_type": extraction_result["file_type"],
        "extraction_success": extraction_result["success"],
        "total_pages": extraction_result["total_pages"],
        "total_text_elements": extraction_result["total_text_elements"],
        "invoice_data": invoice_data,
        "detailed_results": extraction_result["page_results"]
    }

    # Save results
    output_file = os.path.join(output_dir, f"{Path(file_path).stem}_improved.json")

    try:
        with open(output_file, "w", encoding="utf-8") as f:
            json.dump(result, f, ensure_ascii=False, indent=2)

        print(f"✅ Results saved to: {output_file}")

        # Print summary with improved field detection
        print(f"\n📊 IMPROVED PARSING SUMMARY:")
        print(f"   📁 File type: {extraction_result['file_type'].upper()}")
        print(f"   📄 Pages processed: {result['total_pages']}")
        print(f"   📝 Text elements found: {result['total_text_elements']}")
        print(f"   🔍 Invoice Number: {invoice_data['invoice_number'] or 'Not found'}")
        print(f"   📅 Invoice Date: {invoice_data['invoice_date'] or 'Not found'}")
        print(f"   ⏰ Due Date: {invoice_data['due_date'] or 'Not found'}")
        print(f"   🏢 Vendor Name: {invoice_data['vendor_name'] or 'Not found'}")
        print(f"   💰 Total Amount: {invoice_data['total_amount'] or 'Not found'}")

        # Show first few extracted texts as sample
        text_strings = [item["text"] if isinstance(item, dict) else item for item in extraction_result["all_texts"]]
        if text_strings:
            print(f"\n📖 Sample extracted texts (first 5):")
            for i, text in enumerate(text_strings[:5], 1):
                print(f"   {i}. {text}")

        return True

    except Exception as e:
        print(f"❌ Failed to save results: {e}")
        return False


def test_improved_parser():
    """Test function to validate the improved parser with your sample data"""

    # Sample data from your invoice
    sample_texts = [
        "J-001060", "001/001頁", "請求書", "101-0031",
        "東京都千代田区東神田1-10-7", "BIZCORE東神田5階",
        "令和6年12月31日", "請求書番号：000547", "株式会社ビリケビ",
        "コンパス株式会社", "御中", "T5010003027547", "代表取締役", "福",
        "104-0061", "1東京都中央区座22-", "座大竹ビテ",
        "TEL:03-6555-7640", "TEL:080-3679-3432", "担当者：福井",
        "毎度ありがとうございます。下記のとおりご請求申しあげます。",
        "税抜金額", "値引・戻り高", "小計", "消費税等", "立替金等", "ご請求額",
        "1,270,774", "0", "1,270,774", "127,000", "0", "1,397,774",
        "お支払期限：令和7年2月20日"
    ]

    result = parse_japanese_invoice_advanced(sample_texts)

    print("🧪 TEST RESULTS:")
    print(f"Invoice Number: {result['invoice_number']}")
    print(f"Invoice Date: {result['invoice_date']}")
    print(f"Due Date: {result['due_date']}")
    print(f"Vendor Name: {result['vendor_name']}")
    print(f"Total Amount: {result['total_amount']}")

    return result


def main():
    # Setup directories
    INPUT_DIR = "invoices"
    OUTPUT_DIR = "output"

    # Create output directory
    os.makedirs(OUTPUT_DIR, exist_ok=True)

    # Check if input directory exists
    if not os.path.exists(INPUT_DIR):
        print(f"❌ Input directory '{INPUT_DIR}' not found!")
        return

    # Initialize PaddleOCR
    print("🚀 Initializing PaddleOCR...")
    ocr = initialize_paddleocr()

    if ocr is None:
        print("❌ Cannot proceed without PaddleOCR. Please check your installation.")
        return

    # Find supported files
    supported_files = get_supported_files(INPUT_DIR)

    if not supported_files:
        print(f"❌ No supported files found in '{INPUT_DIR}' directory!")
        print("Supported formats: PDF, JPG, JPEG, PNG, BMP, TIFF, TIF")
        return

    # Let user select files to process
    selected_files = select_files_to_process(supported_files)

    if not selected_files:
        print("👋 No files selected. Goodbye!")
        return

    # Process selected files
    print(f"\n🔄 Processing {len(selected_files)} file(s)...")
    successful = 0
    failed = 0

    for file_name in selected_files:
        file_path = os.path.join(INPUT_DIR, file_name)

        if process_single_file(file_path, OUTPUT_DIR, ocr):
            successful += 1
        else:
            failed += 1

        # Ask if user wants to continue (except for the last file)
        if file_name != selected_files[-1]:
            continue_choice = input(f"\n⏭️  Continue to next file? (y/n): ").strip().lower()
            if continue_choice != 'y':
                print("⏸️  Processing stopped by user.")
                break

    # Final summary
    print(f"\n{'=' * 60}")
    print(f"🏁 FINAL SUMMARY")
    print(f"{'=' * 60}")
    print(f"✅ Successfully processed: {successful}")
    print(f"❌ Failed: {failed}")
    print(f"📁 Results saved in: {OUTPUT_DIR}")


if __name__ == "__main__":
    # Uncomment the line below to test the parser with sample data
    # test_improved_parser()

    # Run the main application
    main()