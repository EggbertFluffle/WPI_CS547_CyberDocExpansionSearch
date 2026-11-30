const form = document.getElementById("search-form");
const input = document.getElementById("search-input");
const button = document.getElementById("search-button");
const status = document.getElementById("status");
const results = document.getElementById("results");

function showStatus(message) {
	status.textContent = message;
}

function setLoading(loading) {
	button.disabled = loading;
	button.textContent = loading ? "Searching…" : "Search";
}

function renderResults(items) {
	results.replaceChildren();

	if (!items.length) {
		const empty = document.createElement("li");
		empty.className = "result";
		empty.textContent = "No results found.";
		results.append(empty);
		return;
	}

	for (const item of items) {
		const card = document.createElement("li");
		card.className = "result";

		const title = document.createElement("h2");
		title.textContent = `#${item.rank} · ${item.exploit_id}`;

		const file = document.createElement("p");
		file.className = "file";
		const fileLabel = document.createElement("span");
		fileLabel.className = "label";
		fileLabel.textContent = "File: ";
		const filePath = document.createElement("code");
		filePath.textContent = item.file;
		file.append(fileLabel, filePath);

		const explanation = document.createElement("p");
		explanation.className = "explanation";
		explanation.textContent = item.explanation;

		card.append(title, file, explanation);
		results.append(card);
	}
}

form.addEventListener("submit", async (event) => {
	event.preventDefault();

	const query = input.value.trim();
	if (!query) {
		showStatus("Enter a query to search.");
		return;
	}

	setLoading(true);
	showStatus("Searching…");
	results.replaceChildren();

	try {
		const response = await fetch(`/search?query=${encodeURIComponent(query)}`, {
			headers: { Accept: "application/json" },
		});
		const data = await response.json().catch(() => ({}));

		if (!response.ok) {
			showStatus(data.detail || `Search failed (HTTP ${response.status}).`);
			return;
		}

		const items = Array.isArray(data.results) ? data.results : [];
		renderResults(items);
		showStatus(`${items.length} result${items.length === 1 ? "" : "s"} for “${query}”`);
	} catch (error) {
		showStatus("Could not reach the search backend. Is the server running?");
	} finally {
		setLoading(false);
	}
});
