import asyncio
import io
from pathlib import Path

from starlette.datastructures import UploadFile

from apps.api import main as api


def test_auto_rig_endpoint_uses_bundled_linden_skeleton_and_returns_dae(monkeypatch, tmp_path):
    blender = tmp_path / "blender"
    blender.write_text("fake executable")

    def fake_run(command, **kwargs):
        assert command[1:4] == ["-b", "--python", str(api._BUNDLE_ROOT / "core" / "blender" / "auto_rig.py")]
        source, skeleton, output = map(Path, command[-3:])
        assert source.suffix == ".obj"
        assert skeleton == api._DEFAULT_AVATAR_DIR / "avatar_skeleton.xml"
        fixture = Path(__file__).parent / "fixtures" / "minimal_rigged.dae"
        dae = fixture.read_bytes().replace(b"mRoot", b"mPelvis")
        output.write_bytes(dae)
        return type("Completed", (), {"returncode": 0, "stdout": "", "stderr": ""})()

    monkeypatch.setattr(api.subprocess, "run", fake_run)

    async def run():
        upload = UploadFile(filename="custom_head.obj", file=io.BytesIO(b"v 0 0 0"))
        response = await api.auto_rig_mesh(upload, str(blender))
        assert response.media_type == "model/vnd.collada+xml"
        assert response.headers["content-disposition"].endswith('filename="slhead_rigged.dae"')
        return b"".join([chunk async for chunk in response.body_iterator])

    payload = asyncio.run(run())
    assert b"<COLLADA" in payload
    assert len(payload) > 512



def test_auto_rig_rejects_morph_controllers_instead_of_dropping_shape_keys(monkeypatch, tmp_path):
    blender = tmp_path / "blender"
    blender.write_text("fake executable")

    def fake_run(command, **kwargs):
        output = Path(command[-1])
        fixture = Path(__file__).parent / "fixtures" / "minimal_rigged.dae"
        dae = fixture.read_bytes().replace(b"mRoot", b"mPelvis")
        dae = dae.replace(b"</COLLADA>", b"<morph/></COLLADA>")
        output.write_bytes(dae)
        return type("Completed", (), {"returncode": 0, "stdout": "", "stderr": ""})()

    monkeypatch.setattr(api.subprocess, "run", fake_run)

    async def run():
        upload = UploadFile(filename="custom_head.obj", file=io.BytesIO(b"v 0 0 0"))
        try:
            await api.auto_rig_mesh(upload, str(blender))
        except api.HTTPException as exc:
            assert exc.status_code == 422
            assert "does not yet preserve" in exc.detail
        else:
            raise AssertionError("unsupported Morph controllers must not be silently discarded")

    asyncio.run(run())


def test_auto_rig_rejects_unsupported_formats():
    async def run():
        upload = UploadFile(filename="head.xyz", file=io.BytesIO(b"mesh"))
        try:
            await api.auto_rig_mesh(upload, "blender")
        except api.HTTPException as exc:
            assert exc.status_code == 415
        else:
            raise AssertionError("unsupported format should be rejected")

    asyncio.run(run())



def test_auto_rig_rejects_non_integer_vertex_weight_count(monkeypatch, tmp_path):
    blender = tmp_path / "blender"
    blender.write_text("fake executable")

    def fake_run(command, **kwargs):
        output = Path(command[-1])
        dae = b'<COLLADA><library_controllers><controller id="c"><skin source="#mesh"><source id="joints"><Name_array id="ja" count="1">mHead</Name_array><technique_common><accessor source="#ja" count="1"/></technique_common></source><source id="weights"><float_array id="wa" count="1">1.0</float_array><technique_common><accessor source="#wa" count="1"/></technique_common></source><source id="bind"><float_array id="ba" count="16">1 0 0 0 0 1 0 0 0 0 1 0 0 0 0 1</float_array><technique_common><accessor source="#ba" count="1" stride="16"/></technique_common></source><joints><input semantic="JOINT" source="#joints"/><input semantic="INV_BIND_MATRIX" source="#bind"/></joints><vertex_weights count="bad"><input semantic="JOINT" source="#joints" offset="0"/><input semantic="WEIGHT" source="#weights" offset="1"/><vcount>1</vcount><v>0 0</v></vertex_weights></skin></controller></library_controllers><node id="mHead" sid="mHead" name="mHead" type="JOINT"/></COLLADA>';
        output.write_bytes(dae + b" " * 600)
        return type("Completed", (), {"returncode": 0, "stdout": "", "stderr": ""})()

    monkeypatch.setattr(api.subprocess, "run", fake_run)

    async def run():
        upload = UploadFile(filename="custom_head.obj", file=io.BytesIO(b"v 0 0 0"))
        try:
            await api.auto_rig_mesh(upload, str(blender))
        except api.HTTPException as exc:
            assert exc.status_code == 422
            assert "count is not an integer" in exc.detail
        else:
            raise AssertionError("malformed vertex_weights count should be rejected")

    asyncio.run(run())



def test_blender_worker_rejects_versions_without_supported_collada_io():
    worker = Path(api._BUNDLE_ROOT / "core" / "blender" / "auto_rig.py").read_text(encoding="utf-8")
    assert "version >= (5, 0, 0)" in worker
    assert "version < (4, 2, 0)" in worker
    assert "Blender 4.5 LTS" in worker
    assert 'export_global_forward_selection="X"' in worker
    assert 'export_global_up_selection="Z"' in worker
    assert "apply_global_orientation=True" in worker
    assert "open_sim=True" in worker
    assert "include_animations=False" in worker
    assert "required_properties" in worker
    assert "exporter.get_rna_type().properties" in worker
    assert "addon_enable(module=\"io_scene_dae\")" not in worker
