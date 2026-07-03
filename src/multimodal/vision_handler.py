"""
vision_handler.py — MatrixFlow SovereignAI Vision Handler
==========================================================
Handles multimodal image analysis using local Ollama vision models.

Phase 7 (Primary):  qwen2.5vl:7b
Phase 8 (Secondary): llava:7b-v1.6

All inference is local — no cloud calls, no telemetry.
"""

from __future__ import annotations

import base64
import json
import os
import pathlib
import sys
import tempfile
import urllib.error
import urllib.request
from typing import Any, Dict, List, Optional, Tuple

# ---------------------------------------------------------------------------
# Resolve project root so this module can be run directly
# ---------------------------------------------------------------------------
_HERE = pathlib.Path(__file__).resolve()
_SRC_DIR = _HERE.parent.parent          # src/
_PROJECT_ROOT = _SRC_DIR.parent         # project root
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

from src.router.ollama_client import OllamaClient  # noqa: E402

# ---------------------------------------------------------------------------
# Module-level constants
# ---------------------------------------------------------------------------
SUPPORTED_FORMATS: List[str] = [".jpg", ".jpeg", ".png", ".bmp", ".webp"]

PRIMARY_VISION_MODEL: str = "qwen2.5vl:7b"
SECONDARY_VISION_MODEL: str = "llava:7b-v1.6"

_TEMP_PREFIX: str = "matrixflow_vision_"


# ---------------------------------------------------------------------------
# VisionHandler
# ---------------------------------------------------------------------------

class VisionHandler:
    """
    Multimodal image analysis handler for MatrixFlow SovereignAI.

    Wraps Ollama vision models to provide:
      - Local file analysis
      - URL-based image analysis (download → temp file → analyze → cleanup)
      - Dual-image comparison
      - Automatic primary/secondary model fallback

    Parameters
    ----------
    ollama_url : str
        Base URL of the running Ollama instance.
        Defaults to ``http://localhost:11434``.
    """

    def __init__(self, ollama_url: str = "http://localhost:11434") -> None:
        self.ollama_url: str = ollama_url
        self._client: OllamaClient = OllamaClient(base_url=ollama_url)

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    def _validate_extension(self, path: str) -> None:
        """
        Raise ``ValueError`` if *path* has an unsupported image extension.

        Parameters
        ----------
        path : str
            File path to validate.

        Raises
        ------
        ValueError
            When the file extension is not in ``SUPPORTED_FORMATS``.
        """
        ext = pathlib.Path(path).suffix.lower()
        if ext not in SUPPORTED_FORMATS:
            raise ValueError(
                f"Unsupported image format '{ext}'. "
                f"Supported: {', '.join(SUPPORTED_FORMATS)}"
            )

    def _encode_image(self, image_path: str) -> str:
        """
        Read an image file from disk and return its Base64-encoded string.

        Parameters
        ----------
        image_path : str
            Absolute or relative path to the image file.

        Returns
        -------
        str
            Base64-encoded representation of the image bytes.

        Raises
        ------
        ValueError
            If the file extension is not supported.
        FileNotFoundError
            If the file does not exist.
        IOError
            If the file cannot be read.
        """
        self._validate_extension(image_path)

        resolved = pathlib.Path(image_path).resolve()
        if not resolved.exists():
            raise FileNotFoundError(f"Image file not found: {image_path}")
        if not resolved.is_file():
            raise IsADirectoryError(f"Path is a directory, not a file: {image_path}")

        with open(resolved, "rb") as fh:
            raw_bytes = fh.read()

        return base64.b64encode(raw_bytes).decode("utf-8")

    def _encode_image_url(self, url: str) -> str:
        """
        Download an image from *url* and return its Base64-encoded string.

        Performs a simple HEAD-free direct GET; respects a 30-second timeout.

        Parameters
        ----------
        url : str
            HTTP or HTTPS URL pointing to an image resource.

        Returns
        -------
        str
            Base64-encoded representation of the downloaded image bytes.

        Raises
        ------
        urllib.error.URLError
            If the network request fails.
        ValueError
            If the downloaded content appears to be non-image data (>0 bytes check).
        """
        req = urllib.request.Request(
            url,
            headers={"User-Agent": "MatrixFlow-VisionHandler/1.0"},
        )
        try:
            with urllib.request.urlopen(req, timeout=30) as response:
                raw_bytes = response.read()
        except urllib.error.HTTPError as exc:
            raise urllib.error.URLError(
                f"HTTP {exc.code} downloading image from {url}: {exc.reason}"
            ) from exc
        except urllib.error.URLError as exc:
            raise urllib.error.URLError(
                f"Failed to download image from {url}: {exc.reason}"
            ) from exc

        if not raw_bytes:
            raise ValueError(f"Downloaded empty content from URL: {url}")

        return base64.b64encode(raw_bytes).decode("utf-8")

    def _call_vision_model(
        self,
        model: str,
        prompt: str,
        image_b64_list: List[str],
    ) -> str:
        """
        Send a vision inference request to a specific Ollama model.

        Parameters
        ----------
        model : str
            Ollama model tag (e.g. ``qwen2.5vl:7b``).
        prompt : str
            Text prompt accompanying the image(s).
        image_b64_list : List[str]
            One or more Base64-encoded image strings.

        Returns
        -------
        str
            Raw text response from the model.

        Raises
        ------
        RuntimeError
            If the Ollama client returns an error or empty response.
        """
        response: Any = self._client.generate(
            model=model,
            prompt=prompt,
            images=image_b64_list,
        )

        # OllamaClient.generate() may return a dict or a plain string
        if isinstance(response, dict):
            text = response.get("response", "")
        elif isinstance(response, str):
            text = response
        else:
            text = str(response)

        if not text:
            raise RuntimeError(
                f"Model '{model}' returned an empty response."
            )
        return text.strip()

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def analyze_image(
        self,
        image_path: str,
        question: str = "Describe this image in detail.",
    ) -> str:
        """
        Analyze a local image file using the vision models.

        Tries ``PRIMARY_VISION_MODEL`` (qwen2.5vl:7b) first; if that fails
        for any reason it falls back to ``SECONDARY_VISION_MODEL``
        (llava:7b-v1.6).

        Parameters
        ----------
        image_path : str
            Path to the image file on disk.
        question : str
            Natural-language question / instruction about the image.

        Returns
        -------
        str
            The model's analysis text.

        Raises
        ------
        RuntimeError
            If *both* models fail.
        """
        image_b64 = self._encode_image(image_path)

        # ---- Primary model attempt ----
        try:
            print(
                f"[VisionHandler] Trying primary model: {PRIMARY_VISION_MODEL}",
                file=sys.stderr,
            )
            return self._call_vision_model(
                model=PRIMARY_VISION_MODEL,
                prompt=question,
                image_b64_list=[image_b64],
            )
        except Exception as primary_exc:  # noqa: BLE001
            print(
                f"[VisionHandler] Primary model failed ({primary_exc}); "
                f"falling back to {SECONDARY_VISION_MODEL}.",
                file=sys.stderr,
            )

        # ---- Secondary model fallback ----
        try:
            return self._call_vision_model(
                model=SECONDARY_VISION_MODEL,
                prompt=question,
                image_b64_list=[image_b64],
            )
        except Exception as secondary_exc:  # noqa: BLE001
            raise RuntimeError(
                f"Both vision models failed.\n"
                f"  Primary  ({PRIMARY_VISION_MODEL}): already reported above.\n"
                f"  Secondary ({SECONDARY_VISION_MODEL}): {secondary_exc}"
            ) from secondary_exc

    def analyze_image_url(
        self,
        url: str,
        question: str = "Describe this image in detail.",
    ) -> str:
        """
        Download an image from *url*, analyze it, then clean up the temp file.

        Parameters
        ----------
        url : str
            HTTP/HTTPS URL of the image.
        question : str
            Natural-language question / instruction about the image.

        Returns
        -------
        str
            The model's analysis text.

        Raises
        ------
        urllib.error.URLError
            If the image cannot be downloaded.
        RuntimeError
            If both vision models fail.
        """
        # Determine a reasonable suffix from the URL path
        url_path = urllib.parse.urlparse(url).path if False else url  # simple fallback
        # Naive suffix detection
        suffix = ".jpg"
        for fmt in SUPPORTED_FORMATS:
            if url.lower().endswith(fmt):
                suffix = fmt
                break

        # Write to a temp file
        tmp_fd, tmp_path = tempfile.mkstemp(prefix=_TEMP_PREFIX, suffix=suffix)
        try:
            # Download the raw bytes and save
            req = urllib.request.Request(
                url,
                headers={"User-Agent": "MatrixFlow-VisionHandler/1.0"},
            )
            with urllib.request.urlopen(req, timeout=30) as response:
                raw_bytes = response.read()

            with os.fdopen(tmp_fd, "wb") as fh:
                fh.write(raw_bytes)

            # Analyze the saved temp file
            return self.analyze_image(tmp_path, question=question)

        finally:
            # Always clean up the temporary file
            try:
                os.unlink(tmp_path)
            except OSError:
                pass  # already gone — that's fine

    def compare_images(
        self,
        image_path1: str,
        image_path2: str,
        question: str = "Compare these two images.",
    ) -> str:
        """
        Encode two images and send them together in a single model request.

        Parameters
        ----------
        image_path1 : str
            Path to the first image.
        image_path2 : str
            Path to the second image.
        question : str
            Comparison question / instruction.

        Returns
        -------
        str
            The model's comparison analysis.

        Raises
        ------
        RuntimeError
            If both models fail.
        """
        b64_1 = self._encode_image(image_path1)
        b64_2 = self._encode_image(image_path2)
        image_list = [b64_1, b64_2]

        # ---- Primary model attempt ----
        try:
            print(
                f"[VisionHandler] Comparing images with {PRIMARY_VISION_MODEL}",
                file=sys.stderr,
            )
            return self._call_vision_model(
                model=PRIMARY_VISION_MODEL,
                prompt=question,
                image_b64_list=image_list,
            )
        except Exception as primary_exc:  # noqa: BLE001
            print(
                f"[VisionHandler] Primary comparison failed ({primary_exc}); "
                f"falling back to {SECONDARY_VISION_MODEL}.",
                file=sys.stderr,
            )

        # ---- Secondary model fallback ----
        try:
            return self._call_vision_model(
                model=SECONDARY_VISION_MODEL,
                prompt=question,
                image_b64_list=image_list,
            )
        except Exception as secondary_exc:  # noqa: BLE001
            raise RuntimeError(
                f"Both vision models failed during comparison.\n"
                f"  Secondary ({SECONDARY_VISION_MODEL}): {secondary_exc}"
            ) from secondary_exc

    # ------------------------------------------------------------------
    # Convenience helpers
    # ------------------------------------------------------------------

    def list_supported_formats(self) -> List[str]:
        """Return the list of supported image file extensions."""
        return list(SUPPORTED_FORMATS)

    def get_model_info(self) -> Dict[str, str]:
        """Return a dict describing the configured vision models."""
        return {
            "primary": PRIMARY_VISION_MODEL,
            "secondary": SECONDARY_VISION_MODEL,
            "phase_primary": "Phase 7",
            "phase_secondary": "Phase 8",
        }


# ---------------------------------------------------------------------------
# __main__ — quick CLI usage
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(
        prog="vision_handler",
        description="MatrixFlow SovereignAI — local vision analysis",
    )
    parser.add_argument(
        "image",
        nargs="?",
        help="Path or URL of the image to analyze.",
    )
    parser.add_argument(
        "-q", "--question",
        default="Describe this image in detail.",
        help="Question to ask about the image (default: detailed description).",
    )
    parser.add_argument(
        "--compare",
        metavar="IMAGE2",
        help="Second image path for comparison mode.",
    )
    parser.add_argument(
        "--url",
        action="store_true",
        help="Treat the positional argument as a URL, not a local path.",
    )
    parser.add_argument(
        "--ollama-url",
        default="http://localhost:11434",
        help="Ollama base URL (default: http://localhost:11434).",
    )
    args = parser.parse_args()

    handler = VisionHandler(ollama_url=args.ollama_url)

    if not args.image:
        parser.print_help()
        print(
            "\nUsage examples:\n"
            "  python vision_handler.py photo.jpg\n"
            "  python vision_handler.py photo.jpg -q 'What objects are in this image?'\n"
            "  python vision_handler.py img1.png --compare img2.png\n"
            "  python vision_handler.py https://example.com/photo.jpg --url\n",
            file=sys.stderr,
        )
        sys.exit(1)

    try:
        if args.compare:
            print(f"Comparing '{args.image}' vs '{args.compare}' …\n")
            result = handler.compare_images(
                args.image, args.compare, question=args.question
            )
        elif args.url:
            print(f"Downloading and analyzing URL: {args.image} …\n")
            result = handler.analyze_image_url(args.image, question=args.question)
        else:
            print(f"Analyzing: {args.image} …\n")
            result = handler.analyze_image(args.image, question=args.question)

        print("=" * 60)
        print(result)
        print("=" * 60)

    except (FileNotFoundError, ValueError, RuntimeError) as exc:
        print(f"[ERROR] {exc}", file=sys.stderr)
        sys.exit(1)
    except KeyboardInterrupt:
        print("\nAborted by user.", file=sys.stderr)
        sys.exit(130)
