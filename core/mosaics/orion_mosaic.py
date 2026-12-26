import datetime

from context import context
from testing.test_frames import copy_testdata_frames, make_synthetic_frames


def add_orion_mosaic_images(panes=[1, 2, 3, 4], add_calibration_frames=True, dest_dir=None, **kwargs):
    dest_dir = dest_dir or context.input_dirs[0]
    if 1 in panes:
        copy_testdata_frames(
            target_name="Orion Pane 1",
            start_datetime=datetime.datetime(2024, 2, 5, 16, 29, 43),
            dest_dir=dest_dir,
            **kwargs,
        )
    if 2 in panes:
        copy_testdata_frames(
            target_name="Orion Pane 2",
            start_datetime=datetime.datetime(2024, 2, 5, 17, 29, 43),
            dest_dir=dest_dir,
            **kwargs,
        )
    if 3 in panes:
        copy_testdata_frames(
            target_name="Orion Pane 3",
            start_datetime=datetime.datetime(2024, 2, 5, 18, 29, 43),
            dest_dir=dest_dir,
            **kwargs,
        )
    if 4 in panes:
        copy_testdata_frames(
            target_name="Orion Pane 4",
            start_datetime=datetime.datetime(2024, 2, 5, 19, 29, 43),
            dest_dir=dest_dir,
            **kwargs,
        )

    if add_calibration_frames:
        add_orion_calibration_frames(dest_dir, **kwargs)


def add_orion_calibration_frames(dest_dir, **kwargs):
    """Darks, bias and flats that match the Orion lights."""
    make_synthetic_frames(
        prefix="dark",
        number=5,
        image_type="Dark",
        start_datetime=datetime.datetime(2024, 2, 4, 18, 29, 43),
        fill_value=100,
        instrument="ZWO ASI6200MM Pro",
        width_pixels=9576,
        height_pixels=6388,
        temperature=-20,
        exposure=300,
        dest_dir=dest_dir,
        **kwargs,
    )
    make_synthetic_frames(
        prefix="bias",
        number=7,
        image_type="Bias",
        start_datetime=datetime.datetime(2024, 2, 5, 18, 29, 43),
        fill_value=50,
        instrument="ZWO ASI6200MM Pro",
        width_pixels=9576,
        height_pixels=6388,
        temperature=-20,
        exposure=300,
        dest_dir=dest_dir,
        **kwargs,
    )
    make_synthetic_frames(
        prefix="flat",
        number=11,
        image_type="Flat",
        start_datetime=datetime.datetime(2024, 2, 6, 18, 29, 43),
        fill_value=50,
        instrument="ZWO ASI6200MM Pro",
        width_pixels=9576,
        height_pixels=6388,
        temperature=-20,
        exposure=300,
        # The Orion lights are FOCALLEN=350; a flat from another optical
        # train is refused outright (`_chronological_flat`), so the
        # fixture's flat must be shot through the same one.
        focal_length_m=0.35,
        dest_dir=dest_dir,
        **kwargs,
    )


def add_lendable_pane(pane: int, dest_dir: str) -> None:
    """One panel as a master the share gate lends: six lights (the suite's
    three, twice, apart by their noise) with darks, bias and flats. The
    frames of app/two_macs.sh: files only, with nothing put in any store."""
    for prefix, hour in (("", 16), ("again_", 20)):
        copy_testdata_frames(target_name=f"Orion Pane {pane}", dest_dir=dest_dir, prefix=prefix, random_seed=pane,
                             start_datetime=datetime.datetime(2024, 2, 5, hour + pane, 29, 43))
    add_orion_calibration_frames(dest_dir, random_seed=pane, seed_metadata=False)
