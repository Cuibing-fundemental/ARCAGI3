const $ = id => document.getElementById(id);
let games = [], sessionId = null, currentView = null, busy = false;
const label = token => token.replace("symbol-", "").toUpperCase();
async function request(path, body) {
  const response = await fetch(path, body ? {method: "POST", headers: {"Content-Type": "application/json"}, body: JSON.stringify(body)} : {});
  const data = await response.json();
  if (!response.ok) throw new Error(data.error || "Request failed.");
  return data;
}
function levels() {
  const game = games.find(item => item.id === $("game").value);
  const previous = $("level").value;
  $("level").replaceChildren(...(game?.levels || []).map(level => { const option = document.createElement("option"); option.value = level.id; option.textContent = level.id; return option; }));
  if (game?.levels.some(level => level.id === previous)) $("level").value = previous;
  $("level").disabled = !game; $("reset").disabled = !game;
}
async function refreshGames() {
  try {
    const data = await request("/api/games");
    const old = $("game").value, oldLevel = $("level").value;
    const oldGame = games.find(item => item.id === old);
    games = data.games;
    $("game").replaceChildren(...games.map(game => { const option = document.createElement("option"); option.value = game.id; option.textContent = game.id; return option; }));
    if (games.some(game => game.id === old)) $("game").value = old;
    $("game").disabled = !games.length; levels();
    const current = games.find(game => game.id === $("game").value);
    if (sessionId && (!current || current.id !== old || !current.levels.some(level => level.id === oldLevel) || current.revision !== oldGame?.revision)) {
      sessionId = null; currentView = null; $("board").textContent = "Campaign changed. Start the level again."; $("actions").replaceChildren(); $("status").textContent = "Ready";
    }
    $("notice").textContent = games.length ? "Detected " + games.length + " local campaign(s)." : "No supported campaigns found. Run the synthetic demo first.";
  } catch (error) { $("notice").textContent = "Cannot reach the local server: " + error.message; }
}
async function startLevel() {
  try { const data = await request("/api/start", {game_id: $("game").value, level_id: $("level").value}); sessionId = data.session_id; currentView = data.view; $("feedback").textContent = ""; render(); }
  catch (error) { $("feedback").textContent = error.message; }
}
function render() {
  if (!currentView) return;
  const view = currentView; $("title").textContent = view.level_id; $("status").textContent = view.status; $("board").replaceChildren();
  if (view.type === "sequence") for (let i = 0; i < view.target.length; i++) {
    const tile = document.createElement("span"); tile.className = "tile" + (view.tokens[i] ? "" : " empty"); tile.textContent = view.tokens[i] ? label(view.tokens[i]) : "·"; $("board").append(tile);
  } else { $("board").textContent = "Unsupported view type: " + view.type; }
  $("target").textContent = $("show-target").checked ? "Target: " + view.target.map(label).join(" → ") : "Target hidden";
  $("actions").replaceChildren();
  for (const action of view.actions) {
    const button = document.createElement("button"); button.textContent = action.label; button.disabled = busy; if (action.id === "commit") button.className = "submit";
    button.addEventListener("click", async () => {
      if (busy) return; busy = true; render();
      try { const data = await request("/api/action", {session_id: sessionId, action}); currentView = data.view; $("feedback").textContent = data.message; }
      catch (error) { $("feedback").textContent = error.message; }
      finally { busy = false; render(); }
    }); $("actions").append(button);
  }
  $("history").replaceChildren(...view.history.map(item => { const li = document.createElement("li"); li.textContent = item; return li; }));
}
$("game").addEventListener("change", () => { levels(); startLevel(); });
$("level").addEventListener("change", startLevel);
$("reset").addEventListener("click", startLevel);
$("show-target").addEventListener("change", render);
refreshGames(); setInterval(refreshGames, 3000);
