"""Exercise published click courses through the normal local HTTP entry point."""
from pathlib import Path

from fastapi.testclient import TestClient

from pipeline_new.actions import encode_click, read_actions
from pipeline_new.app import create_app
from pipeline_new.common import read_json, write_json


def main():
    root = Path(__file__).resolve().parents[1]
    project = read_json(root / "run_summary.json")["project_id"]
    results = read_json(root / "stage6/search_results.json")["results"]
    variant = [row for row in results if row["variant"] == "A"]
    paths = [list(read_actions(root / "stage6" / row["actions_file"], row["action_count"])) for row in variant]
    url = f"/api/projects/{project}/play"
    headers = {"X-Workbench": "1"}

    with TestClient(create_app(root / "workbench", testing=True)) as client:
        def play(actions):
            response = client.post(url, headers=headers, json={"variant": "A", "actions": actions})
            response.raise_for_status()
            return response.json()

        start = play([])
        assert start["coordinate_clicks"] and 6 in start["actions"]
        assert start["level_index"] == 0 and start["state"]["ink"] == 0
        selected = play([encode_click(16, 48)])
        assert selected["state"]["ink"] == 1
        assert selected["pixels"][52][13:19] == [0] * 6
        missed = play([encode_click(63, 63)])
        assert missed["state"]["ink"] == 0 and missed["state"]["turns"] == 1
        assert missed["state"]["panel"] == start["state"]["panel"]

        invalid = client.post(url, headers=headers, json={"variant": "A", "actions": [6]})
        assert invalid.status_code == 400, invalid.text

        next_board = play(paths[0])
        assert next_board["level_index"] == 1 and next_board["completed"] == 1
        assert next_board["coordinate_clicks"] and next_board["state"]["turns"] == 0
        detail = play(paths[0] + [encode_click(46, 44)])
        assert detail["level_index"] == 1 and detail["state"]["panel"][1] == 1
        assert sum(bool(cell) for cell in detail["state"]["panel"]) == 1

        completed = play([action for path in paths for action in path])
        assert completed["engine_state"] == "WIN" and completed["completed"] == 3
        assert play([])["state"] == start["state"]

    evidence = {"status": "passed", "palette_click": True, "missed_click": True,
                "bare_action6_rejected": True, "next_level_preview": True,
                "detail_click": True, "campaign_win": True, "restart": True}
    write_json(root / "checks" / "play_api_result.json", evidence)
    print("Published click course passed interactive play checks.")


if __name__ == "__main__":
    main()
