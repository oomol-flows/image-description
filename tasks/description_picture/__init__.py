from oocana import Context
import os
import base64
import requests
import json
import tempfile
from PIL import Image

#region generated meta
import typing
from oocana import LLMModelOptions
class Inputs(typing.TypedDict):
    image_path: str
    vl_model: LLMModelOptions
class Outputs(typing.TypedDict):
    output: str
#endregion

def compress_image_if_needed(image_path: str, max_size_mb: float = 1.0) -> str:
    """
    Compress image if file size exceeds max_size_mb.
    Returns path to the compressed image or original path if no compression needed.
    """
    file_size_mb = os.path.getsize(image_path) / (1024 * 1024)

    if file_size_mb <= max_size_mb:
        return image_path

    # Open and compress the image
    with Image.open(image_path) as img:
        # Convert RGBA to RGB if necessary (for JPEG)
        if img.mode in ('RGBA', 'LA', 'P'):
            # Create a white background
            background = Image.new('RGB', img.size, (255, 255, 255))
            if img.mode == 'P':
                img = img.convert('RGBA')
            background.paste(img, mask=img.split()[-1] if img.mode == 'RGBA' else None)
            img = background

        # Calculate compression quality to meet size requirement
        quality = 95
        temp_path = None

        while quality > 10:
            # Create temporary file
            temp_fd, temp_path = tempfile.mkstemp(suffix='.jpg')
            os.close(temp_fd)

            try:
                # Save with current quality
                img.save(temp_path, 'JPEG', quality=quality, optimize=True)

                # Check file size
                compressed_size_mb = os.path.getsize(temp_path) / (1024 * 1024)

                if compressed_size_mb <= max_size_mb:
                    return temp_path

                # Remove temp file and try lower quality
                os.unlink(temp_path)
                quality -= 10

            except Exception:
                if temp_path and os.path.exists(temp_path):
                    os.unlink(temp_path)
                raise

        # If we can't compress enough, resize the image
        if temp_path:
            os.unlink(temp_path)

        # Resize image to reduce file size
        width, height = img.size
        scale_factor = 0.8

        while scale_factor > 0.3:
            new_width = int(width * scale_factor)
            new_height = int(height * scale_factor)
            resized_img = img.resize((new_width, new_height), Image.Resampling.LANCZOS)

            temp_fd, temp_path = tempfile.mkstemp(suffix='.jpg')
            os.close(temp_fd)

            try:
                resized_img.save(temp_path, 'JPEG', quality=85, optimize=True)
                compressed_size_mb = os.path.getsize(temp_path) / (1024 * 1024)

                if compressed_size_mb <= max_size_mb:
                    return temp_path

                os.unlink(temp_path)
                scale_factor -= 0.1

            except Exception:
                if temp_path and os.path.exists(temp_path):
                    os.unlink(temp_path)
                raise

        # Fallback: return original if all compression attempts failed
        return image_path

def main(params: Inputs, context: Context) -> Outputs:
    image_path = params["image_path"]
    vl_model = params["vl_model"]

    # Validate input file exists
    if not os.path.exists(image_path):
        raise FileNotFoundError(f"Image file not found: {image_path}")

    # Compress image if needed (over 1MB)
    try:
        compressed_image_path = compress_image_if_needed(image_path, max_size_mb=1.0)

        # Read and encode image to base64
        with open(compressed_image_path, "rb") as image_file:
            image_data = image_file.read()
            image_base64 = base64.b64encode(image_data).decode('utf-8')

        # Clean up temporary file if it was created
        if compressed_image_path != image_path and os.path.exists(compressed_image_path):
            try:
                os.unlink(compressed_image_path)
            except:
                pass  # Ignore cleanup errors

    except Exception as e:
        raise ValueError(f"Failed to process image file: {str(e)}")

    # Determine image format (use jpeg if image was compressed)
    if compressed_image_path != image_path:
        image_format = 'jpeg'  # Compressed images are saved as JPEG
    else:
        file_extension = os.path.splitext(image_path)[1].lower()
        if file_extension in ['.jpg', '.jpeg']:
            image_format = 'jpeg'
        elif file_extension == '.png':
            image_format = 'png'
        elif file_extension == '.gif':
            image_format = 'gif'
        elif file_extension == '.bmp':
            image_format = 'bmp'
        elif file_extension == '.webp':
            image_format = 'webp'
        else:
            image_format = 'jpeg'  # Default format

    # Prepare the API request
    api_url = f"{context.oomol_llm_env.get('base_url')}/v1/chat/completions"
    api_key = context.oomol_llm_env.get('api_key')

    headers = {
        'Authorization': f"Bearer {api_key}",
        'Content-Type': 'application/json'
    }

    # Prepare the message with image
    messages = [
        {
            "role": "user",
            "content": [
                {
                    "type": "text",
                    "text": "Please provide a detailed description of this image. Describe what you see, including objects, people, scene, colors, composition, and any other relevant details."
                },
                {
                    "type": "image_url",
                    "image_url": {
                        "url": f"data:image/{image_format};base64,{image_base64}"
                    }
                }
            ]
        }
    ]

    # Prepare the request payload
    payload = {
        "model": vl_model.get("model", "oomol-chat"),
        "messages": messages,
        "temperature": vl_model.get("temperature", 0),
        "top_p": vl_model.get("top_p", 0.5),
        "max_tokens": vl_model.get("max_tokens", 4096)
    }

    try:
        # Make the API request
        response = requests.post(api_url, headers=headers, json=payload, timeout=120)
        response.raise_for_status()

        # Parse the response
        result = response.json()

        if 'choices' not in result or len(result['choices']) == 0:
            raise ValueError("Invalid API response format: no choices found")

        # Extract the description
        description = result['choices'][0]['message']['content']

        return {"output": description}

    except requests.exceptions.Timeout:
        raise Exception("Request timeout, please check network connection")
    except requests.exceptions.RequestException as e:
        raise Exception(f"API request failed: {str(e)}")
    except json.JSONDecodeError:
        raise Exception("Invalid JSON response from API")
    except KeyError as e:
        raise Exception(f"Missing expected field in API response: {str(e)}")
    except Exception as e:
        raise Exception(f"Image description generation failed: {str(e)}")
