from m1_local.cli import _demo_data_dir
from m1_local.studio.store import StudioStore


def test_demo_imports_once(tmp_path):
    for _ in range(2):
        assert _demo_data_dir(tmp_path) == tmp_path
        store = StudioStore(tmp_path / "studio.sqlite")
        try:
            runs = store.list_runs()
            assert len(runs) == 1
            assert "shipping-threshold" in runs[0]["workflow_name"]
        finally:
            store.close()
