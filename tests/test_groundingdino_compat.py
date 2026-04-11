"""
tests/test_groundingdino_compat.py
===================================
Regression tests for groundingdino / transformers compatibility.

Problem:
    transformers >= 5.0 removed ``get_head_mask`` from ``ModuleUtilsMixin``.
    ``BertModelWarper.__init__`` (bertwarper.py:29) tries to copy it as an
    instance attribute:

        self.get_head_mask = bert_model.get_head_mask   # AttributeError on 5.x

    This caused ``LangSAM(model_type='vit_h')`` to raise AttributeError at
    build time, surfacing as if the model download had failed.

Fix applied to (system package):
    groundingdino/models/GroundingDINO/bertwarper.py

    Line 29 was changed from:
        self.get_head_mask = bert_model.get_head_mask
    to:
        if hasattr(bert_model, 'get_head_mask'):
            self.get_head_mask = bert_model.get_head_mask
        else:
            self.get_head_mask = lambda head_mask, num_hidden_layers, is_chunked=False: (
                [None] * num_hidden_layers
            )

Why tests do NOT import torch/groundingdino:
    In the conda-run test environment (git-bash → conda run -n eo pytest),
    `import torch` causes a Windows fatal exception (STATUS_ENTRYPOINT_NOT_FOUND /
    0xc0000139) due to DLL loading order issues.  This kills the entire pytest
    process before any test result is recorded.
    The notebook kernel handles DLL setup via Cell 0 and succeeds; the CLI
    subprocess does not.

    We therefore test the fix at two levels:
        1. File-content test — verify the patch IS in bertwarper.py
        2. Logic test     — verify the fallback lambda behaves correctly,
                            using plain Python mocks (no torch, no nn.Module)
"""

import site
import pytest
from pathlib import Path


# ---------------------------------------------------------------------------
# Locate bertwarper.py without importing groundingdino (avoids torch DLL)
# ---------------------------------------------------------------------------

def _find_bertwarper_path() -> Path | None:
    """Return the path to groundingdino's bertwarper.py, or None if not found."""
    candidates = [Path(sp) for sp in site.getsitepackages()]
    # Also check user site-packages
    user_sp = site.getusersitepackages()
    if user_sp:
        candidates.append(Path(user_sp))
    for base in candidates:
        p = base / 'groundingdino' / 'models' / 'GroundingDINO' / 'bertwarper.py'
        if p.exists():
            return p
    return None


BERTWARPER_PATH = _find_bertwarper_path()


# ---------------------------------------------------------------------------
# Helper: replicate the patched __init__ logic as plain Python
# ---------------------------------------------------------------------------

def _patched_warper_init(bert_model):
    """Reproduce the patched BertModelWarper attribute-copy logic.

    Uses a plain object instead of nn.Module so no torch DLL is needed.
    Mirrors exactly what bertwarper.py now does at lines 27-37.
    """
    class _Warper:
        pass

    obj = _Warper()
    obj.get_extended_attention_mask = bert_model.get_extended_attention_mask
    obj.invert_attention_mask = bert_model.invert_attention_mask

    # --- the patched block ---
    if hasattr(bert_model, 'get_head_mask'):
        obj.get_head_mask = bert_model.get_head_mask
    else:
        obj.get_head_mask = lambda head_mask, num_hidden_layers, is_chunked=False: (
            [None] * num_hidden_layers
        )
    return obj


class _MockBert:
    """Minimal mock of BertModel — no torch dependency."""

    def get_extended_attention_mask(self, *a, **kw):
        return None

    def invert_attention_mask(self, *a, **kw):
        return None


# ---------------------------------------------------------------------------
# Test class 1: verify the physical patch is in place
# ---------------------------------------------------------------------------

class TestBertwarperPatchPresent:
    """File-content regression test — does NOT require torch or groundingdino."""

    def test_bertwarper_py_exists(self):
        """groundingdino must be installed for the whole SAM pipeline to work."""
        assert BERTWARPER_PATH is not None, (
            'groundingdino/models/GroundingDINO/bertwarper.py not found in any '
            'site-packages directory.  Is groundingdino-py installed in the eo env?'
        )

    def test_patch_hasattr_check_present(self):
        """bertwarper.py must contain the hasattr guard for get_head_mask."""
        if BERTWARPER_PATH is None:
            pytest.skip('groundingdino not installed')

        content = BERTWARPER_PATH.read_text(encoding='utf-8')
        assert "hasattr(bert_model, 'get_head_mask')" in content, (
            "bertwarper.py is missing the transformers-5.x compatibility patch.\n"
            "Expected to find:  hasattr(bert_model, 'get_head_mask')\n"
            "This patch ensures LangSAM works with transformers >= 5.0 where "
            "get_head_mask was removed from ModuleUtilsMixin."
        )

    def test_patch_fallback_lambda_present(self):
        """The fallback lambda must also be present in the patched file."""
        if BERTWARPER_PATH is None:
            pytest.skip('groundingdino not installed')

        content = BERTWARPER_PATH.read_text(encoding='utf-8')
        assert '[None] * num_hidden_layers' in content, (
            "bertwarper.py is missing the fallback lambda that returns "
            "[None] * num_hidden_layers when get_head_mask is absent."
        )

    def test_bare_attribute_copy_removed(self):
        """The original bare assignment must NOT be present (it would break on transformers 5.x)."""
        if BERTWARPER_PATH is None:
            pytest.skip('groundingdino not installed')

        content = BERTWARPER_PATH.read_text(encoding='utf-8')
        # The old line was exactly: "        self.get_head_mask = bert_model.get_head_mask"
        # After the patch, it should be inside an if/else block.
        # We check that the bare unconditional assignment no longer exists.
        # The unconditional assignment was at 8-space indentation (method body).
        # After the patch it moves to 12-space indentation (inside `if` block).
        # We check that no line at exactly 8 spaces contains the bare copy.
        BARE = '        self.get_head_mask = bert_model.get_head_mask'
        bare_lines = [ln for ln in content.splitlines() if ln.rstrip() == BARE]
        assert not bare_lines, (
            "bertwarper.py still contains the bare unconditional assignment at "
            "method-body indentation (8 spaces):\n"
            "    self.get_head_mask = bert_model.get_head_mask\n"
            "This breaks with transformers >= 5.0.  The assignment must be "
            "inside a hasattr guard (12-space indentation)."
        )


# ---------------------------------------------------------------------------
# Test class 2: verify fallback logic (plain Python, no torch)
# ---------------------------------------------------------------------------

class TestGetHeadMaskFallbackLogic:
    """Test the fallback logic in isolation — no torch or nn.Module required."""

    def test_original_used_when_present(self):
        """When bert_model has get_head_mask, the warper uses it."""
        sentinel = object()

        mock = _MockBert()
        mock.get_head_mask = lambda hm, n, ch=False: sentinel

        warper = _patched_warper_init(mock)
        assert warper.get_head_mask(None, 12) is sentinel

    def test_fallback_installed_when_absent(self):
        """When bert_model lacks get_head_mask, the warper gets a fallback."""
        mock = _MockBert()
        assert not hasattr(mock, 'get_head_mask')

        warper = _patched_warper_init(mock)
        assert hasattr(warper, 'get_head_mask'), (
            'Fallback get_head_mask must be set on warper when absent on bert_model'
        )

    def test_fallback_none_mask_returns_none_list(self):
        """Fallback get_head_mask(None, n) returns [None] * n."""
        mock = _MockBert()
        warper = _patched_warper_init(mock)

        result = warper.get_head_mask(None, 4)
        assert result == [None, None, None, None]

    @pytest.mark.parametrize('num_layers', [2, 6, 12, 24])
    def test_fallback_length_matches_num_layers(self, num_layers):
        """Fallback list length equals num_hidden_layers for any model depth."""
        mock = _MockBert()
        warper = _patched_warper_init(mock)

        result = warper.get_head_mask(None, num_layers)
        assert len(result) == num_layers
        assert all(x is None for x in result)

    def test_fallback_callable(self):
        """The fallback is callable with (head_mask, num_hidden_layers)."""
        mock = _MockBert()
        warper = _patched_warper_init(mock)
        result = warper.get_head_mask(None, 12)
        assert isinstance(result, list)

    def test_other_attributes_still_copied(self):
        """Patching get_head_mask does not break the other attribute copies."""
        mock = _MockBert()
        warper = _patched_warper_init(mock)
        assert hasattr(warper, 'get_extended_attention_mask')
        assert hasattr(warper, 'invert_attention_mask')
