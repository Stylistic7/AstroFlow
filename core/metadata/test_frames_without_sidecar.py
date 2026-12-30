"""Which frames of a raw data folder need their metadata computed because
no sidecar lies beside them, and why an unmounted volume has none."""
from file_io.sidecar import sidecar_path_for
from metadata.image_metadata import frames_without_sidecar
from metadata.library_scan import scan_dir


def test_a_frame_without_a_sidecar_needs_computing_only_in_a_folder_that_is_there(tmp_path):
    night = tmp_path / "2026-12-01"
    night.mkdir()
    for name in ("Light_001.fits", "Light_002.fits"):
        (night / name).write_bytes(b"pixels")
    sidecar_path_for(night / "Light_001.fits").write_text("{}")
    listing = scan_dir(tmp_path).listing

    assert [str(rel) for rel in frames_without_sidecar(tmp_path, listing, fresh=True)] == ["2026-12-01/Light_002.fits"]
    # The same record reused because the volume is not mounted: its frames and
    # sidecars cannot be seen, and none of them is taken for unmeasured.
    assert frames_without_sidecar(tmp_path / "unmounted", listing, fresh=False) == []
