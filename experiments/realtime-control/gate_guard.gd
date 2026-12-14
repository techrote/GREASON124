extends SceneTree
## Headless Godot fixture. Synthetic clock, no model, no game scene.

class GateAdvisor:
	var world_epoch: int = 0
	var last_request: int = 0
	var last_consumed: int = 0
	var advice: int = -1
	var shadow: bool = true

	func issue(tick: int, revision: int) -> Dictionary:
		last_request += 1
		return {"epoch": world_epoch, "request": last_request,
			"revision": revision, "tick": tick}

	func reset() -> void:
		world_epoch += 1
		advice = -1

	func apply_reply(ticket: Dictionary, candidate: Variant, now: int, revision: int,
			fallback: int, legal_actions: Array[int]) -> int:
		if typeof(candidate) != TYPE_INT or not legal_actions.has(candidate):
			return fallback
		var age: int = now - int(ticket.get("tick", -1000))
		var request: int = int(ticket.get("request", -1))
		if age < 0 or age > 3:
			return fallback
		if ticket.get("epoch") != world_epoch or ticket.get("revision") != revision:
			return fallback
		if request != last_request or request <= last_consumed:
			return fallback
		last_consumed = request
		advice = candidate
		return fallback if shadow else advice

var failures := 0
var checks := 0
func check(ok: bool, label: String) -> void:
	checks += 1
	if not ok:
		failures += 1
		push_error(label)

func _initialize() -> void:
	var g := GateAdvisor.new()
	var legal: Array[int] = [0, 1]
	var t := g.issue(10, 2)
	check(g.apply_reply(t, 1, 12, 2, 0, legal) == 0 and g.advice == 1, "shadow logs without actuation")
	g.shadow = false
	check(g.apply_reply(t, 1, 12, 2, 0, legal) == 0, "duplicate rejected")
	t = g.issue(20, 3)
	check(g.apply_reply(t, 1, 24, 3, 0, legal) == 0, "late result rejected")
	check(g.apply_reply(t, 1, 19, 3, 0, legal) == 0, "future ticket rejected")
	check(g.apply_reply(t, 1, 21, 4, 0, legal) == 0, "changed state rejects advice")
	check(g.apply_reply(t, 2, 21, 3, 0, legal) == 0, "unavailable action rejected")
	check(g.apply_reply(t, "1", 21, 3, 0, legal) == 0, "malformed result rejected")
	var newer := g.issue(22, 3)
	check(g.apply_reply(t, 1, 23, 3, 0, legal) == 0, "superseded result rejected")
	check(g.apply_reply(newer, 1, 25, 3, 0, legal) == 1, "valid result accepted at deadline")
	t = g.issue(30, 3)
	g.reset()
	check(g.advice == -1 and g.apply_reply(t, 1, 31, 3, 0, legal) == 0, "world reset invalidates in-flight advice")
	print("GATE_GUARD ", JSON.stringify({"checks": checks, "failures": failures}))
	quit(1 if failures else 0)
