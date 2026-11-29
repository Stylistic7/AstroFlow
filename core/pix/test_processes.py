"""Every PixInsight process as a function: the inventory parses, each
process renders the JavaScript PixInsight expects, and a wrong name or
parameter is named back with a hint."""
import pytest

import pix.processes as processes
from pix.image import Image
from pix.recipe import Recipe
from pix.tasks.js import Enum


def _image():
    recipe = Recipe(input_filenames=[])
    return Image(view_id="v1", recipe=recipe)


def test_the_inventory_has_every_process_and_every_default_parses():
    names = processes.names()
    assert len(names) >= 110 and {"SCNR", "ImageIntegration", "PixelMath", "CurvesTransformation"} <= set(names)
    unparsed = []
    for name in names:
        p = processes.get(name)
        for k, v in p.defaults.items():
            if isinstance(v, Enum) and not (v.count(".") == 1 and v.replace(".", "").replace("_", "").isalnum()):
                unparsed.append(f"{name}.{k} = {v}")
    # One legacy table carries enumeration names inside its rows; it is kept
    # as the JavaScript PixInsight wrote, which PixInsight reads back as is.
    assert [x.split(" = ")[0] for x in unparsed] == ["ATrousWaveletTransformV1.layers"], unparsed


def test_defaults_are_pixinsights_own():
    scnr = processes.SCNR
    assert scnr.defaults == {"amount": 1.0, "protectionMethod": Enum("SCNR.AverageNeutral"),
                             "colorToRemove": Enum("SCNR.Green"), "preserveLightness": True}
    assert isinstance(processes.ImageIntegration.defaults["images"], list)       # a table: rows
    assert processes.PixelMath.defaults["expression"] == ""


def test_a_process_renders_its_step_with_the_changed_parameter_and_the_defaults():
    image = processes.SCNR(_image(), amount=0.8)
    js = image.recipe.steps[-1].javascript
    assert "var P = new SCNR;" in js and "P.amount = 0.8;" in js and "P.protectionMethod = SCNR.AverageNeutral;" in js
    assert 'P.executeOn(View.viewById("v1"));' in js
    glob = processes.ImageIntegration.globally(image, images=[[True, "/a.xisf", "", ""]])
    js = glob.recipe.steps[-1].javascript
    assert "P.executeGlobal();" in js and 'P.images = [[true, "/a.xisf", "", ""]];' in js


def test_a_wrong_parameter_or_process_is_named_with_a_hint():
    with pytest.raises(TypeError, match="SCNR has no parameter 'amout' \\(did you mean 'amount'\\?\\)"):
        processes.SCNR(_image(), amout=0.5)
    with pytest.raises(AttributeError, match="no process 'ScNR'.*SCNR"):
        processes.ScNR
    assert "SCNR" in dir(processes)


def test_the_curated_tasks_are_not_replaced():
    from pix.tasks import blurxterminator
    assert blurxterminator.BlurXTerminator is not processes.BlurXTerminator
    # PixInsight's own default beside AstroFlow's tuned one
    assert processes.BlurXTerminator.defaults["sharpen_stars"] == 0.5
    assert blurxterminator._DEFAULT_PARAMETERS["sharpen_stars"] == 0.25
