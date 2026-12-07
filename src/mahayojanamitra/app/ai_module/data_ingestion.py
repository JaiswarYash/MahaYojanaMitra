from __future__ import annotations
import io
import hashlib
import json
import re
import tempfile
import zipfile
from dataclasses import dataclass, replace
from threading import Lock
from pathlib import Path
from functools import cached_property
from typing import Protocol