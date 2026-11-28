"""Shared test setup."""

import os

# answer.py builds the Mistral client at import time and needs a key.
# A dummy value is enough because every test replaces the client with a fake.
os.environ.setdefault("MISTRAL_API_KEY", "test-key")
