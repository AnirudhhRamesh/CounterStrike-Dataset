"""WebDataset exports preserve match data independently of dataset splits."""

import io
import json
import subprocess
import tarfile
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import av
import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
from dataset.labels.actions_states import ACTIONS_SCHEMA, BUTTONS, STATE_SCHEMA
from dataset.labels.alignment import pack_clip_labels
from dataset.postprocessing.packing import pack_webdataset


def read_samples(root):
    """Read packed sample metadata through the release shard index."""
    from dataset.cs2_dataset import CounterStrikeDataset

    table = CounterStrikeDataset(root).clips.drop(columns="members")
    table["shard"] = table.shard.map(lambda path: Path(path).relative_to(root).as_posix())
    return table


class PackingTests(unittest.TestCase):
    def write_rounds(self, root):
        """Create small match tables and distinct media for testing round packing."""
        selection, verified = [], []
        for match_index in range(3):
            match_id = f"{match_index:010d}"
            map_name = ("de_dust2", "de_nuke", "de_inferno")[match_index]
            match = root / f"clips/map={map_name}/match={match_id}"
            clips, actions, states = [], [], []
            for round_idx in range(7):
                start = 100 + round_idx * 10
                for pov_idx in range(2):
                    key = f"match_{match_id}__r{round_idx:03d}_p{pov_idx:02d}"
                    clip = match / f"round={round_idx:03d}/pov={pov_idx:02d}"
                    clip.mkdir(parents=True)
                    for name in ("rgb.mp4", "audio.flac"):
                        (clip / name).write_bytes(f"{key}-{name}".encode())
                    clips.append(dict(sample_key=key, map=map_name, match_id=match_id, round_idx=round_idx, pov_idx=pov_idx,
                                      player_id=pov_idx, team_side="CT", frame0_tick=start, frames=2,
                                      fps=32, frame_tick_stride=2, num_audio_samples=3000, audio_sample_rate=48000, audio_channels=2, status="complete"))
                    selection.append(dict(sample_key=key, map=map_name, match_id=match_id, frames=2, frame0_tick=start))
                    for tick in range(start - 1, start + 5):
                        actions.append(dict(tick=tick, player_id=pov_idx, round_idx=round_idx, delta_pitch=1.,
                                            delta_yaw=float(match_index + round_idx + pov_idx), weapon_select=0,
                                            **{name.lower(): False for name in BUTTONS}))
                        states.append(dict(tick=tick, player_id=pov_idx, round_idx=round_idx, player_alive=True,
                                           active_weapon_id=7, inventory_ids=[7], health=100, kills=round_idx,
                                           took_fire_damage=False))
            verified.extend(clips)
            pd.DataFrame(clips).assign(frames=999).to_parquet(match / "render.parquet", index=False)
            for name, rows, schema in (("actions", actions, ACTIONS_SCHEMA), ("states", states, STATE_SCHEMA)):
                pq.write_table(pa.Table.from_pylist(rows, schema=schema), match / f"{name}.parquet")
        pd.DataFrame(verified).rename(columns={"frames":"num_frames"}).to_parquet(root / "verified.parquet", index=False)
        split = root / "train.parquet"
        pd.DataFrame(selection)[["map","match_id"]].drop_duplicates().to_parquet(split, index=False)
        return split

    def test_seeded_whole_round_groups_and_release_index(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            self.write_rounds(root)
            result = pack_webdataset(root, root / "first", clips_path=root / "verified.parquet")
            samples = read_samples(root / "first")
            self.assertEqual(result["seed"], 42)
            self.assertEqual(result["rounds_per_shard"], 5)
            self.assertEqual([row["rounds"] for row in result["shards"]], [5, 2, 5, 2, 5, 2])
            self.assertEqual([row["samples"] for row in result["shards"]], [10, 4, 10, 4, 10, 4])
            self.assertEqual(samples.sample_key.nunique(), 42)
            self.assertNotIn("split", samples.columns)
            self.assertTrue(samples.groupby(["match_id", "round_idx"]).shard.nunique().eq(1).all())
            self.assertTrue(samples.groupby("shard")["map"].nunique().eq(1).all())

            for entry in result["shards"]:
                shard_path = root / "first" / entry["file"]
                self.assertEqual(entry["bytes"], shard_path.stat().st_size)
                indexed = samples[samples.shard == entry["file"]]
                with tarfile.open(shard_path) as archive:
                    keys = [member.name.removesuffix(".metadata.json") for member in archive if member.name.endswith(".metadata.json")]
                    self.assertEqual(keys, indexed.sample_key.tolist())
                    for row in indexed.itertuples():
                        metadata = json.load(archive.extractfile(f"{row.sample_key}.metadata.json"))
                        self.assertEqual(metadata, {key: value for key, value in row._asdict().items() if key not in ("Index", "shard")})
                        source = root / f"clips/map={row.map}/match={row.match_id}/round={row.round_idx:03d}/pov={row.pov_idx:02d}"
                        for name in ("rgb.mp4", "audio.flac"):
                            self.assertEqual(archive.extractfile(f"{row.sample_key}.{name}").read(), (source / name).read_bytes())
                        match = source.parent.parent
                        expected = pack_clip_labels(pd.read_parquet(match / "actions.parquet"), pd.read_parquet(match / "states.parquet"),
                                                    player_id=row.player_id, frame0_tick=row.frame0_tick, frames=row.frames)
                        for name, labels in zip(("actions", "states"), expected):
                            packed = np.load(io.BytesIO(archive.extractfile(f"{row.sample_key}.{name}.npy").read()), allow_pickle=False)
                            self.assertEqual(packed.dtype, labels.dtype)
                            self.assertEqual(packed.tobytes(), labels.tobytes())

            # The seed controls order; input row order does not.
            pd.read_parquet(root / "verified.parquet").iloc[::-1].to_parquet(root / "verified.parquet", index=False)
            pack_webdataset(root, root / "repeat", clips_path=root / "verified.parquet", seed=42)
            pd.testing.assert_frame_equal(samples, read_samples(root / "repeat"))
            pack_webdataset(root, root / "different", clips_path=root / "verified.parquet", seed=43)
            changed = read_samples(root / "different")
            self.assertNotEqual(samples.sample_key.tolist(), changed.sample_key.tolist())
            self.assertEqual(set(samples.sample_key), set(changed.sample_key))

    def test_packing_reads_corrected_ammo_directly_from_states(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            self.write_rounds(root)
            match = root / "clips/map=de_dust2/match=0000000000"
            states = pd.read_parquet(match / "states.parquet")
            states["ammo_reserve"] = pd.array([300] * len(states), dtype="UInt16")
            states.to_parquet(match / "states.parquet", index=False)
            original = (match / "states.parquet").read_bytes()
            result = pack_webdataset(root, root / "packed", clips_path=root / "verified.parquet")
            from dataset.cs2_dataset import CounterStrikeDataset
            (root / "packed/release.json").write_text('{"files": []}')
            reader = CounterStrikeDataset(root / "packed")
            row = reader.clips[reader.clips.sample_key.eq("match_0000000000__r000_p00")].iloc[0]
            labels = reader.read_states(row)
            self.assertTrue((labels["ammo_reserve"] == 300).all())
            self.assertEqual(labels["ammo_reserve"].dtype, np.dtype("uint16"))
            self.assertEqual((match / "states.parquet").read_bytes(), original)
            self.assertEqual(result["samples"], 42)
            self.assertFalse((root / "annotations").exists())

    def test_empty_selection_writes_empty_indexes_without_shards(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            split = root / "train.parquet"
            pd.DataFrame(columns=["sample_key", "map", "match_id"]).to_parquet(split, index=False)
            pd.DataFrame(columns=["sample_key","map","match_id","round_idx","pov_idx","num_frames"]).to_parquet(root / "verified.parquet", index=False)
            result = pack_webdataset(root, root / "shards", clips_path=root / "verified.parquet")
            self.assertEqual(result["samples"], 0)
            self.assertEqual(result["shards"], [])
            index = pd.read_parquet(root / "shards/indexes/shards.parquet")
            self.assertTrue(index.empty)
            self.assertTrue({"file", "map", "samples", "rounds", "frames", "bytes", "match_id"}.issubset(index.columns))
            self.assertFalse(list((root / "shards").rglob("*.tar")))

    def test_packing_does_not_require_split_files(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            self.write_rounds(root).unlink()
            result = pack_webdataset(root, root, clips_path=root / "verified.parquet")
            self.assertEqual(result["samples"], 42)
            self.assertNotIn("split", read_samples(root).columns)

    def test_matches_pack_independently_and_splits_can_change(self):
        from dataset.cs2_dataset import CounterStrikeDataset
        from dataset.utils import sha256

        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            self.write_rounds(root)
            verified = pd.read_parquet(root / "verified.parquet")
            # Two matches on one map must still occupy separate shards.
            (root / "clips/map=de_nuke/match=0000000001").rename(root / "clips/map=de_dust2/match=0000000001")
            verified.loc[verified.match_id.eq("0000000001"), "map"] = "de_dust2"
            for match_id, clips in verified.groupby("match_id"):
                clips.to_parquet(root / "one-match.parquet", index=False)
                pack_webdataset(root, root, clips_path=root / "one-match.parquet")

            index = pd.read_parquet(root / "indexes/shards.parquet")
            self.assertNotIn("split", index.columns)
            self.assertEqual(int(index.samples.sum()), 42)
            self.assertTrue(index.apply(lambda row: row.file.startswith(f"shards/map={row['map']}/match={row.match_id}/"), axis=1).all())
            self.assertTrue(read_samples(root).groupby("shard").match_id.nunique().eq(1).all())
            hashes = {name: sha256(root / name) for name in index.file}
            (root / "splits").mkdir()
            for name, match_ids in (("train", ["0000000000"]), ("test", ["0000000001"]), ("val", [])):
                pd.DataFrame({"match_id": match_ids}).to_parquet(root / f"splits/{name}.parquet", index=False)
            self.assertEqual(len(CounterStrikeDataset(root).clips), 42)
            self.assertEqual(set(CounterStrikeDataset(root, split="train").clips.match_id), {"0000000000"})
            self.assertEqual(set(CounterStrikeDataset(root, split="test").clips.match_id), {"0000000001"})
            self.assertEqual(len(CounterStrikeDataset(root, split="val")), 0)

            pd.DataFrame({"match_id": ["0000000002"]}).to_parquet(root / "splits/train.parquet", index=False)
            self.assertEqual(set(CounterStrikeDataset(root, split="train").clips.match_id), {"0000000002"})
            self.assertEqual(hashes, {name: sha256(root / name) for name in index.file})
            pd.testing.assert_frame_equal(index, pd.read_parquet(root / "indexes/shards.parquet"))

    def test_failed_or_interrupted_pack_closes_and_removes_unfinished_shard(self):
        for error in (RuntimeError("packing failed"), KeyboardInterrupt()):
            with self.subTest(error=type(error).__name__), tempfile.TemporaryDirectory() as temporary:
                root = Path(temporary)
                match = root / "clips/map=de_dust2/match=0123456789"
                match.mkdir(parents=True)
                key = "match_0123456789__r000_p00"
                pd.DataFrame([dict(sample_key=key, map="de_dust2", match_id="0123456789", status="complete", round_idx=0, pov_idx=0, player_id=0, frame0_tick=10, frames=2, frame_tick_stride=2)]).to_parquet(match / "clips.parquet", index=False)
                pd.read_parquet(match / "clips.parquet").rename(columns={"frames":"num_frames"}).to_parquet(root / "verified.parquet", index=False)
                for name in ("actions", "states"):
                    pd.DataFrame({"tick": [10, 12]}).to_parquet(match / f"{name}.parquet", index=False)
                split = root / "train.parquet"
                pd.DataFrame([dict(sample_key=key, map="de_dust2", match_id="0123456789")]).to_parquet(split, index=False)

                opened = []
                open_tar = tarfile.open

                def open_shard(*args, **kwargs):
                    archive = open_tar(*args, **kwargs)
                    opened.append((archive, archive.fileobj))
                    return archive

                with patch("dataset.postprocessing.packing.tarfile.open", side_effect=open_shard), patch("dataset.postprocessing.packing.pack_clip_labels", side_effect=error):
                    with self.assertRaises(type(error)):
                        pack_webdataset(root, root / "shards", clips_path=root / "verified.parquet")

                self.assertEqual(len(opened), 1)
                self.assertTrue(opened[0][0].closed)
                self.assertTrue(opened[0][1].closed)
                self.assertFalse(list((root / "shards").rglob("*.tar")))
                self.assertFalse(list((root / "shards").rglob("*.tmp")))
                self.assertFalse((root / "shards/indexes/shards.parquet").exists())

    def test_raw_parquet_to_self_describing_shard(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            match = root / "clips/map=de_dust2/match=0123456789"
            clip = match / "round=000/pov=00"
            clip.mkdir(parents=True)
            subprocess.run(
                ["ffmpeg", "-nostdin", "-v", "error", "-f", "lavfi", "-i",
                 "testsrc2=size=32x16:rate=32", "-f", "lavfi", "-i",
                 "anullsrc=r=48000:cl=stereo", "-t", "0.0625", "-c:v", "libx264",
                 "-an", str(clip / "rgb.mp4"), "-t", "0.0625", "-map", "1:a:0", "-c:a", "flac", str(clip / "audio.flac")], check=True,
            )
            actions = [dict(tick=t, player_id=0, round_idx=0, delta_pitch=1., delta_yaw=2.,
                            weapon_select=0, **{name.lower(): False for name in BUTTONS}) for t in range(9, 15)]
            states = [dict(tick=t, player_id=0, round_idx=0, player_alive=True, active_weapon_id=7,
                           inventory_ids=[7, 43], health=100, kills=3, took_fire_damage=False) for t in range(9, 15)]
            for name, rows, schema in [('actions', actions, ACTIONS_SCHEMA), ('states', states, STATE_SCHEMA)]:
                pq.write_table(pa.Table.from_pylist(rows, schema=schema), match / f'{name}.parquet')
            key = "match_0123456789__r000_p00"
            row = dict(sample_key=key, map="de_dust2", match_id="0123456789", round_idx=0, pov_idx=0, player_id=0,
                       team_side="CT", frame0_tick=10, frames=2, fps=32, frame_tick_stride=2,
                       num_audio_samples=3000, audio_sample_rate=48000, audio_channels=2, status="complete")
            pd.DataFrame([row]).rename(columns={'frames':'num_frames'}).to_parquet(root / 'verified.parquet', index=False)
            split = root / 'train.parquet'
            pd.DataFrame([dict(sample_key=key, map="de_dust2", match_id="0123456789", frames=2, frame0_tick=10)]).to_parquet(split, index=False)

            status = []
            result = pack_webdataset(root, root / 'shards', clips_path=root / "verified.parquet", rounds_per_shard=1, on_status=status.append)
            self.assertEqual(status, ["0/1 clips packed · Shard 1/1", "1/1 clips packed · Shard 1/1",
                                      "Finishing shard 1/1", "Writing shard index"])
            self.assertEqual(result['samples'], 1)
            self.assertFalse(list(clip.glob('*.npy')))
            expected = pack_clip_labels(pd.read_parquet(match / 'actions.parquet'), pd.read_parquet(match / 'states.parquet'), player_id=0, frame0_tick=10, frames=2)
            with tarfile.open(root / 'shards/shards/map=de_dust2/match=0123456789/000000.tar') as shard:
                for name in ('rgb.mp4', 'audio.flac'):
                    self.assertEqual(shard.extractfile(f'{key}.{name}').read(), (clip / name).read_bytes())
                for name, array in zip(('actions', 'states'), expected):
                    actual = np.load(io.BytesIO(shard.extractfile(f'{key}.{name}.npy').read()), allow_pickle=False)
                    self.assertEqual(actual.dtype, array.dtype)
                    self.assertEqual(actual.tobytes(), array.tobytes())
                with av.open(io.BytesIO(shard.extractfile(f'{key}.rgb.mp4').read())) as video:
                    self.assertEqual(len(video.streams.audio), 0)
                    self.assertEqual(sum(1 for _ in video.decode(video=0)), 2)
                with av.open(io.BytesIO(shard.extractfile(f'{key}.audio.flac').read())) as audio:
                    self.assertEqual(sum(frame.samples for frame in audio.decode(audio=0)), 3000)
                metadata = json.load(shard.extractfile(f'{key}.metadata.json'))
                self.assertEqual(metadata['frame0_tick'], 10)
                self.assertEqual((metadata['num_audio_samples'], metadata['audio_sample_rate'], metadata['audio_channels']), (3000, 48000, 2))

            from dataset.cs2_dataset import CounterStrikeDataset
            reader = CounterStrikeDataset(root / 'shards', sequence_length=2)
            self.assertEqual(len(reader), 1)
            np.testing.assert_array_equal(reader[0]['states']['kills'], [3, 3])
            self.assertEqual(sorted(p.name for p in clip.iterdir()), ['audio.flac', 'rgb.mp4'])

            from dataset.postprocessing.normalization import compute_normalization_stats
            training = root / 'train.parquet'
            pd.DataFrame({'match_id': ['0123456789']}).to_parquet(training, index=False)
            stats = compute_normalization_stats(root / 'shards', training)
            self.assertEqual(stats['frames'], 2)
            # Packing sums two 64-Hz deltas into each stored 32-Hz action.
            self.assertEqual(stats['stats']['actions.delta_yaw']['mean'], 4)
            self.assertEqual(stats['stats']['state.kills']['mean'], 3)


if __name__ == '__main__':
    unittest.main()


def test_depth_and_mask_videos_are_packed_but_pose_tables_stay_outside(tmp_path):
    from dataset.cs2_dataset import CounterStrikeDataset

    PackingTests().write_rounds(tmp_path)
    verified = pd.read_parquet(tmp_path / 'verified.parquet').iloc[:1]
    verified.to_parquet(tmp_path / 'verified.parquet', index=False)
    clip = tmp_path / 'clips/map=de_dust2/match=0000000000/round=000/pov=00'
    annotations = clip / 'annotations'
    annotations.mkdir()
    (clip / 'metadata.json').write_text(json.dumps(dict(depth=dict(divisor=65535, frames=2))))
    (annotations / 'metadata.json').write_text(json.dumps(dict(encoding='uint8 label IDs; FFV1 lossless', label_map={'0': dict(kind='background'), '1': dict(kind='fp_viewmodel')})))
    (clip / 'poses.parquet').write_bytes(b'outside the shard')
    (clip / 'cameras.parquet').write_bytes(b'outside the shard')
    sources = {'masks': annotations / 'masks.mkv', 'depth': clip / 'depth.mkv'}
    for name, dtype, shape, format_name, pixel_format in (
        ('masks', np.uint8, (8, 8), 'gray', 'gray'),
        ('depth', np.uint16, (8, 8), 'gray16le', 'gray16le'),
    ):
        with av.open(str(sources[name]), 'w') as output:
            stream = output.add_stream('ffv1', rate=32)
            stream.width = stream.height = 8
            stream.pix_fmt = pixel_format
            for index in range(2):
                frame = av.VideoFrame.from_ndarray(np.full(shape, index if name == 'masks' else 30 + index, dtype=dtype), format=format_name)
                frame.pts = index
                for packet in stream.encode(frame):
                    output.mux(packet)
            for packet in stream.encode():
                output.mux(packet)
    packed = tmp_path / 'packed'
    pack_webdataset(tmp_path, packed, clips_path=tmp_path / 'verified.parquet', modalities=('depth', 'masks'))
    base_reader = CounterStrikeDataset(packed)
    assert set(base_reader.clips.iloc[0].members) == {'rgb.mp4', 'audio.flac', 'actions.npy', 'states.npy', 'metadata.json'}
    reader = CounterStrikeDataset(packed, modalities=('depth', 'masks'))
    row = reader.clips.iloc[0]
    assert row.modalities == ['depth', 'masks']
    for name in ('depth', 'masks'):
        body = reader.read_file(row.sample_key, f'{name}.mkv')
        assert body == sources[name].read_bytes()
        with av.open(io.BytesIO(body)) as video:
            assert sum(1 for _ in video.decode(video=0)) == row.frames
    assert set(row.members) == {'rgb.mp4', 'audio.flac', 'actions.npy', 'states.npy', 'metadata.json', 'depth.mkv', 'masks.mkv'}
    assert (clip / 'poses.parquet').read_bytes() == b'outside the shard'
    labels = list(reader.iter_masks(row.sample_key))
    recovered = list(reader.iter_masks(row.sample_key, separated=True))
    assert len(labels) == len(recovered) == row.frames
    for index, regions in enumerate(recovered):
        assert (regions["fp_viewmodel"] == index).all()
        assert not regions["weapons"].any()
        assert not regions["other_players"].any()
    shard = Path(row.shard)
    with tarfile.open(shard) as archive:
        base_members = archive.getnames()
        base_metadata = json.load(archive.extractfile(f"{row.sample_key}.metadata.json"))
    assert len(base_members) == 5
    assert "modalities" not in base_metadata
    index = pd.read_parquet(packed / "indexes/shards.parquet").iloc[0]
    for mode, names in (("depth", ["depth.mkv"]), ("masks", ["masks.mkv"])):
        companion = shard.with_suffix(f".{mode}.tar")
        assert packed / index[f"{mode}_file"] == companion
        assert index[f"{mode}_bytes"] == companion.stat().st_size
        with tarfile.open(companion) as archive:
            assert set(archive.getnames()) == {f"{row.sample_key}.{name}" for name in names} | {"metadata.json"}
            settings = json.load(archive.extractfile("metadata.json"))
            assert settings["samples"] == {}
            assert "frames" not in settings["shared"]
    masks_path = shard.with_suffix(".masks.tar")
    saved_masks = masks_path.with_suffix(".saved")
    masks_path.rename(saved_masks)
    assert len(CounterStrikeDataset(packed)) == len(base_reader)
    assert "depth.mkv" in CounterStrikeDataset(packed, modalities=("depth",)).clips.iloc[0].members
    import pytest
    with pytest.raises(FileNotFoundError):
        CounterStrikeDataset(packed, modalities=("masks",))
    saved_masks.rename(masks_path)
    # Directory discovery must not treat the companion archives as base shards.
    assert len(CounterStrikeDataset(shard.parent)) == len(base_reader)
    # A missing modality must not publish a partial base/companion set.
    (annotations / "masks.mkv").unlink()
    failed = tmp_path / "incomplete"
    with pytest.raises(FileNotFoundError):
        pack_webdataset(tmp_path, failed, clips_path=tmp_path / "verified.parquet", modalities=("depth", "masks"))
    assert not list(failed.rglob("*.tar"))
    assert not list(failed.rglob("*.tmp"))
    assert not (failed / "indexes/shards.parquet").exists()




def test_release_membership_reads_shared_shards_without_copying_metadata(tmp_path):
    import pytest
    from dataset.cs2_dataset import CounterStrikeDataset
    from dataset.utils import sha256

    PackingTests().write_rounds(tmp_path)
    pack_webdataset(tmp_path, tmp_path, clips_path=tmp_path / "verified.parquet")
    metadata = tmp_path / "metadata"
    metadata.mkdir()
    pd.read_parquet(tmp_path / "verified.parquet")[["match_id"]].drop_duplicates().to_parquet(metadata / "matches.parquet", index=False)
    index = pd.read_parquet(tmp_path / "indexes/shards.parquet")
    hashes = {name: sha256(tmp_path / name) for name in index.file}
    release = tmp_path / "releases/small"
    release.mkdir(parents=True)
    for name, ids in (("train", ["0000000000"]), ("val", []), ("test", ["0000000001"])):
        pd.DataFrame({"match_id": pd.Series(ids, dtype="string")}).to_parquet(release / f"{name}.parquet", index=False)

    reader = CounterStrikeDataset(release)
    assert set(reader.clips.match_id) == {"0000000000", "0000000001"}
    train = CounterStrikeDataset(release, split="train")
    assert set(train.clips.match_id) == {"0000000000"}
    assert len(train.read_actions(train.clips.iloc[0])) == 2
    assert set(CounterStrikeDataset(release, split="test").clips.match_id) == {"0000000001"}
    assert len(CounterStrikeDataset(release, split="val")) == 0
    assert hashes == {name: sha256(tmp_path / name) for name in index.file}

    with pytest.raises(ValueError, match="split must"):
        CounterStrikeDataset(release, split="invalid")
    pd.DataFrame({"match_id": ["0000000000"]}).to_parquet(release / "val.parquet", index=False)
    with pytest.raises(ValueError, match="multiple splits"):
        CounterStrikeDataset(release)
    pd.DataFrame({"match_id": ["unknown"]}).to_parquet(release / "val.parquet", index=False)
    with pytest.raises(ValueError, match="missing from central metadata"):
        CounterStrikeDataset(release)


def test_companion_metadata_shares_defaults_and_preserves_clip_differences(tmp_path):
    from dataset.cs2_dataset import CounterStrikeDataset
    from dataset.postprocessing.packing import MASK_FILES
    import pytest

    PackingTests().write_rounds(tmp_path)
    clips = pd.read_parquet(tmp_path / "verified.parquet").iloc[:2]
    clips.to_parquet(tmp_path / "verified.parquet", index=False)
    expected = {}
    for index, row in enumerate(clips.itertuples()):
        clip = tmp_path / "clips" / f"map={row.map}/match={row.match_id}/round={row.round_idx:03d}/pov={row.pov_idx:02d}"
        annotations = clip / "annotations"
        annotations.mkdir()
        depth = dict(encoding="test lossless depth", divisor=65535 if index == 0 else 16777215, frames=2, bytes=99)
        masks = dict(encoding="uint8 label IDs; FFV1 lossless", label_map={"0": dict(kind="background")}, frames=2, fps=32, frame0_tick=row.frame0_tick, width=32, height=16,
                     method="test masks", player_colors={str(index + 1): dict(pov_idx=index)})
        (clip / "metadata.json").write_text(json.dumps(dict(depth=depth)))
        (annotations / "metadata.json").write_text(json.dumps(masks))
        (clip / "depth.mkv").write_bytes(b"test payload")
        for name in MASK_FILES:
            (annotations / name).write_bytes(b"test payload")
        expected[row.sample_key] = dict(depth={key: value for key, value in depth.items() if key not in ("frames", "bytes")},
                                       masks={key: value for key, value in masks.items() if key not in ("frames", "fps", "frame0_tick")})
    output = tmp_path / "packed"
    pack_webdataset(tmp_path, output, clips_path=tmp_path / "verified.parquet", modalities=("depth", "masks"))
    reader = CounterStrikeDataset(output, modalities=("depth", "masks"))
    for row in reader.clips.itertuples():
        assert row.depth == expected[row.sample_key]["depth"]
        assert row.masks == expected[row.sample_key]["masks"]
    for mode, shared_field, varying_field in (("depth", "encoding", "divisor"), ("masks", "method", "player_colors")):
        with tarfile.open(Path(reader.clips.iloc[0].shard).with_suffix(f".{mode}.tar")) as archive:
            metadata = json.load(archive.extractfile("metadata.json"))
            assert shared_field in metadata["shared"]
            assert varying_field not in metadata["shared"]
            assert all(set(override) == {varying_field} for override in metadata["samples"].values())
            assert len(metadata["samples"]) == 2
            assert not any(name.endswith(".metadata.json") for name in archive.getnames())

    # Conflicting frame alignment is rejected before a shard is published.
    first = clips.iloc[0]
    source = tmp_path / "clips" / f"map={first['map']}/match={first.match_id}/round={first.round_idx:03d}/pov={first.pov_idx:02d}/metadata.json"
    metadata = json.loads(source.read_text())
    metadata["depth"]["frames"] = 3
    source.write_text(json.dumps(metadata))
    failed = tmp_path / "invalid"
    with pytest.raises(ValueError, match="depth frames differs"):
        pack_webdataset(tmp_path, failed, clips_path=tmp_path / "verified.parquet", modalities=("depth",))
    assert not list(failed.rglob("*.tar"))
