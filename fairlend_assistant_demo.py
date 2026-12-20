"""Fairlend assistant demo. Uses fictional experiment outputs only.

Run: python fairlend_assistant_demo.py
Live mode: set GEMINI_API_KEY and GEMINI_MODEL, then add --gemini.
GEMINI_MODEL should be a model ID available to your Google AI account.
"""
import argparse
import json
import os
from pathlib import Path
import re
import sys
import ssl
import subprocess
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen

DEMO_OUTPUT = {
    "data_source": "fictional classroom demo",
    "default_probability": 0.62,
    "ebm": {
        "explanation_model": "demo EBM challenger",
        "factors": [
            {"feature": "debt-to-income ratio", "effect": "higher estimated risk"},
            {"feature": "repayment history", "effect": "lower estimated risk"},
        ],
    },
    "dice": {
        "scenario": "smaller hypothetical loan amount",
        "scenario_default_probability": 0.47,
    },
}


def local_summary(output):
    risk = output["default_probability"]
    factors = output["ebm"]["factors"]
    scenario = output["dice"]
    lines = [f"The demo risk model estimates a {risk:.0%} default probability."]
    for factor in factors:
        lines.append(f"EBM links {factor['feature']} to {factor['effect']}.")
    if scenario is None:
        lines.append("DiCE found no feasible scenario in this demo.")
    else:
        scenario_risk = scenario["scenario_default_probability"]
        lines.append(
            f"In the DiCE demo, a {scenario['scenario']} corresponds to "
            f"a {scenario_risk:.0%} model estimate."
        )
    return " ".join(lines)


def gemini_summary(output):
    api_key = os.environ.get("GEMINI_API_KEY", "").strip()
    model = os.environ.get("GEMINI_MODEL", "").strip()
    if not api_key:
        raise ValueError("GEMINI_API_KEY is missing.")
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9._-]*", model):
        raise ValueError("Set GEMINI_MODEL to a valid model ID, such as gemini-2.5-flash.")

    prompt = (
        "Summarize this fictional classroom demo in three plain-English sentences. "
        "Report the supplied probabilities as percentages and keep the EBM "
        "challenger separate from the risk model. Describe the DiCE result as a "
        "hypothetical model estimate. If the scenario is null, state that no "
        "feasible scenario was found. Use only the supplied values. Avoid "
        "eligibility decisions, financial advice, and causal claims.\n"
        + json.dumps(output)
    )
    return generate_text(prompt)


def generate_text(prompt):
    api_key = os.environ["GEMINI_API_KEY"].strip()
    model = os.environ["GEMINI_MODEL"].strip()
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9._-]*", model):
        raise ValueError("Invalid model")
    request = Request(
        f"https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent",
        data=json.dumps({"contents": [{"parts": [{"text": prompt}]}]}).encode("utf-8"),
        headers={"Content-Type": "application/json", "x-goog-api-key": api_key},
        method="POST",
    )
    try:
        with urlopen(request, timeout=20) as response:
            result = json.load(response)
    except URLError as error:
        if sys.platform != "win32" or not isinstance(
            error.reason, ssl.SSLCertVerificationError
        ):
            raise
        result = gemini_windows_request(request)
    candidates = result.get("candidates", [])
    if candidates:
        parts = candidates[0].get("content", {}).get("parts", [])
        summary = " ".join(
            part.get("text", "") for part in parts if not part.get("thought")
        ).strip()
        if summary:
            return summary
    raise ValueError("Gemini returned no summary.")


def gemini_windows_request(request):
    command = """
$ErrorActionPreference = 'Stop'
[Console]::InputEncoding = [Text.UTF8Encoding]::new($false)
[Console]::OutputEncoding = [Text.UTF8Encoding]::new($false)
$body = [Console]::In.ReadToEnd()
try {
    $response = Invoke-WebRequest -UseBasicParsing -Method Post `
        -Uri "https://generativelanguage.googleapis.com/v1beta/models/${env:GEMINI_MODEL}:generateContent" `
        -Headers @{'x-goog-api-key' = $env:GEMINI_API_KEY} `
        -ContentType 'application/json; charset=utf-8' -Body $body -TimeoutSec 20
    [Console]::Write($response.Content)
} catch {
    if ($_.Exception.Response) {
        [Console]::Error.Write([int]$_.Exception.Response.StatusCode)
    }
    exit 1
}
"""
    executable = Path(os.environ.get("SystemRoot", r"C:\Windows")).joinpath(
        "System32", "WindowsPowerShell", "v1.0", "powershell.exe"
    )
    try:
        response = subprocess.run(
            [str(executable), "-NoProfile", "-NonInteractive", "-Command", command],
            input=request.data,
            capture_output=True,
            env={**os.environ, "GEMINI_MODEL": os.environ["GEMINI_MODEL"].strip()},
            timeout=25,
        )
    except FileNotFoundError:
        raise ValueError("Windows PowerShell is unavailable.") from None
    except subprocess.TimeoutExpired:
        raise TimeoutError("Windows PowerShell request timed out.") from None
    if response.returncode:
        status = response.stderr.strip()
        if status.isdigit():
            raise ValueError(f"Gemini returned HTTP {int(status)} via Windows PowerShell.")
        raise ValueError("Gemini connection also failed via Windows PowerShell.")
    return json.loads(response.stdout)

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--gemini", action="store_true", help="Summarize with Gemini.")
    parser.add_argument(
        "--no-scenario", action="store_true", help="Simulate DiCE finding no scenario."
    )
    args = parser.parse_args()
    output = {**DEMO_OUTPUT, "dice": None} if args.no_scenario else DEMO_OUTPUT

    source = "Local template"
    if args.gemini:
        try:
            summary = gemini_summary(output)
            source = "Gemini"
        except HTTPError as error:
            print(f"Gemini returned HTTP {error.code}. Using local summary.", file=sys.stderr)
            summary = local_summary(output)
        except (URLError, TimeoutError) as error:
            reason = error.reason if isinstance(error, URLError) else error
            detail = type(reason).__name__
            error_code = getattr(reason, "errno", None)
            if isinstance(error_code, int):
                detail += f", error {error_code}"
            print(f"Gemini connection failed ({detail}). Using local summary.", file=sys.stderr)
            summary = local_summary(output)
        except json.JSONDecodeError:
            print("Gemini returned invalid JSON. Using local summary.", file=sys.stderr)
            summary = local_summary(output)
        except ValueError as error:
            print(f"{error} Using local summary.", file=sys.stderr)
            summary = local_summary(output)
    else:
        summary = local_summary(output)

    print(f"Fairlend assistant demo ({source})")
    print(summary)


if __name__ == "__main__":
    main()

