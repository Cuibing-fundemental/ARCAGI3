# Local play UI

From the project root run:

    python webui/server.py --port 8000

Open http://127.0.0.1:8000. The server scans the project for supported generated_campaign.json files; use --games-dir PATH to scan another directory. The page refreshes its campaign list every three seconds.

The initial adapter plays the synthetic sequence demo by calling the existing Python SequenceDomain. Sessions are kept in server memory and reset when the server stops. Discovery currently supports synthetic-two-level-demo campaigns only. Future games need a discovery/adapter implementation and a matching renderer; no ARC-AGI engine integration is included.
