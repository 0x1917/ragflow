//
//  Copyright 2026 The InfiniFlow Authors. All Rights Reserved.
//
//  Licensed under the Apache License, Version 2.0 (the "License");
//  you may not use this file except in compliance with the License.
//  You may obtain a copy of the License at
//
//      http://www.apache.org/licenses/LICENSE-2.0
//
//  Unless required by applicable law or agreed to in writing, software
//  distributed under the License is distributed on an "AS IS" BASIS,
//  WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
//  See the License for the specific language governing permissions and
//  limitations under the License.
//

package agentic_rag

import (
	"fmt"
	"regexp"
	"strconv"
	"strings"
)

// Citation support for agentic deliverables.
//
// The naive pipeline earns its [ID:N] markers two probabilistic ways: a
// prompt asking the model to emit them, and an embedding-similarity pass
// (InsertCitations) guessing which sentence came from which chunk. The
// agentic answer needs neither: EVERY factual line already cites
// its provenance explicitly as `chunk_id: <id>`, exactly as the tool output
// printed it. So the port
// is deterministic: extract the cited ids, and let the caller (chat
// pipeline) fetch those chunks and number them; [ID:N] markers are then
// appended mechanically, N being the chunk's position in the reference
// payload the frontend already resolves ([ID:N] -> reference.chunks[N],
// N 0-based — the same contract naive answers ship).

// citedChunkIDRe matches an explicit `chunk_id: <id>` provenance field for a
// corpus chunk or web passage.
var citedChunkIDRe = regexp.MustCompile(`chunk_id:\s*([A-Za-z0-9_-]+)`)

// ExtractCitedChunkIDs returns the chunk ids the deliverable cites, in
// first-appearance order, deduplicated. Ids that appear on several lines
// (the same chunk backing a Tested and a Clue line) yield ONE entry: the
// reference payload lists each chunk once and every occurrence of the id
// gets the same [ID:N] marker.
func ExtractCitedChunkIDs(final string) []string {
	if final == "" {
		return nil
	}
	seen := make(map[string]struct{})
	var out []string
	for _, m := range citedChunkIDRe.FindAllStringSubmatch(final, -1) {
		id := m[1]
		if id == "" {
			continue
		}
		if _, dup := seen[id]; dup {
			continue
		}
		seen[id] = struct{}{}
		out = append(out, id)
	}
	return out
}

// InsertCitationMarkers appends the canonical ` [ID:N]` citation markers for
// every `chunk_id: <id>` occurrence, N being the id's 0-based position in
// chunkIDs. The caller MUST build the reference payload's chunks array in the
// same chunkIDs order — the frontend resolves the marker as
// reference.chunks[N].
//
// Placement is LINE-END, after the line's last backtick: the FOS format wraps
// every matrix/chain line in backticks, and the frontend's citation pass
// skips text inside <code> nodes — a marker inserted next to the chunk_id
// field would render as literal text and never become a clickable citation
// (observed on the 关羽 run: markers present in the SSE payload, invisible in
// the UI). Lines without backticks take the marker right after the last id.
// Ids absent from chunkIDs (e.g. a cited chunk that failed to load) stay
// unmarked rather than pointing at a wrong index, and markers already present
// for a chunk are not duplicated, making the rewrite idempotent.
func InsertCitationMarkers(final string, chunkIDs []string) string {
	if final == "" || len(chunkIDs) == 0 {
		return final
	}
	idx := make(map[string]int, len(chunkIDs))
	for i, id := range chunkIDs {
		if _, dup := idx[id]; dup {
			continue
		}
		idx[id] = i
	}
	lines := strings.Split(final, "\n")
	for li, line := range lines {
		if !strings.Contains(line, "chunk_id:") {
			continue
		}
		matches := citedChunkIDRe.FindAllStringSubmatchIndex(line, -1)
		if len(matches) == 0 {
			continue
		}
		var markers strings.Builder
		seen := make(map[int]bool, len(matches))
		lastEnd := 0
		for _, m := range matches {
			lastEnd = m[1]
			n, ok := idx[line[m[2]:m[3]]]
			if !ok || seen[n] || strings.Contains(line, fmt.Sprintf("[ID:%d]", n)) {
				continue // unresolvable id: keep the text, no marker
			}
			seen[n] = true
			markers.WriteString(" [ID:" + strconv.Itoa(n) + "]")
		}
		if markers.Len() == 0 {
			continue
		}
		// Outside the code span when the line is backtick-wrapped; the
		// marker annotates the whole line, which cites exactly this chunk.
		insertAt := lastEnd
		if bt := strings.LastIndex(line, "`"); bt >= lastEnd {
			insertAt = bt + 1
		}
		lines[li] = line[:insertAt] + markers.String() + line[insertAt:]
	}
	return strings.Join(lines, "\n")
}

// The [ID:n] handle path.
//
// The tool results the model reads carry a `ref="n"` attribute on every passage
// (see EvidenceRegistry), and the prompt asks it to end each corpus-backed line
// with that handle: `[ID:n]`. The number names the passage the model was SHOWN,
// so it is checkable against what actually reached the context — unlike a chunk
// id the model could invent. The two helpers below turn those handles into the
// reference list the client resolves.

// citedRefRE matches the `[ID:n]` handle the model writes.
var citedRefRE = regexp.MustCompile(`\[ID:(\d+)\]`)

// commaCitationRE matches a handle group the model compressed into ONE marker
// ("[ID:47, ID:115]") instead of writing one marker per passage.
var commaCitationRE = regexp.MustCompile(`\[\s*ID\s*:\s*[0-9]+(?:\s*,\s*ID\s*:\s*[0-9]+)+\s*\]`)

var handleNumberRE = regexp.MustCompile(`[0-9]+`)

// ExpandCommaCitations splits a merged handle marker into one canonical marker
// per passage, so both this package's scanner and the client's citation pass
// can resolve it.
//
// A grouped marker matches neither `\[ID:(\d+)\]` nor the client's marker
// regex — both stop at the comma — so it survives every citation pass and
// reaches the UI as literal text instead of a citation. A handle naming a
// passage the registry never published (n >= maxIndex) is dropped rather than
// left pointing out of range. maxIndex <= 0 means the caller has no registry
// to bound against, and the text is left untouched.
func ExpandCommaCitations(answer string, maxIndex int) string {
	if answer == "" || maxIndex <= 0 || !strings.Contains(answer, ",") {
		return answer
	}
	return commaCitationRE.ReplaceAllStringFunc(answer, func(m string) string {
		var b strings.Builder
		for _, num := range handleNumberRE.FindAllString(m, -1) {
			n, err := strconv.Atoi(num)
			if err != nil || n < 0 || n >= maxIndex {
				continue
			}
			b.WriteString("[ID:")
			b.WriteString(strconv.Itoa(n))
			b.WriteString("]")
		}
		return b.String()
	})
}

// bareHandleRE matches a handle written without its prefix ("[109]").
var bareHandleRE = regexp.MustCompile(`\[(\d+)\]`)

// CanonicalizeBareHandles rewrites a bare "[n]" marker to the canonical
// "[ID:n]", so this package's `\[ID:(\d+)\]` scanner can resolve it.
//
// Models sometimes drop the "ID:" prefix from the handle they were shown. A
// bare "[109]" is invisible to that scanner, so the passage never enters the
// reference; the client's marker regex does match it, but renders it as a
// positional citation into the compacted reference list, i.e. pointing at the
// wrong chunk. That is why it must be canonicalized before compaction.
//
// Rules, per "[n]" match (ASCII digits):
//   - n must satisfy 0 <= n < maxIndex; an out-of-range or overflowing number
//     stays as written and does not affect the next match.
//   - A match followed by "(" or ":" is left alone (a Markdown link
//     "[2](url)" or a reference definition "[3]: url").
//   - A match preceded by a letter, digit or "_" is left alone (an index such
//     as "arr[0]"), and so is a match directly after a match skipped that way
//     ("m[1][2]").
//   - A match preceded by a "]" that does not end the previous bare-number
//     match is left alone (the second bracket of a reference-style link
//     "[text][2]").
//
// An answer already carrying canonical markers is rewritten the same way.
// maxIndex <= 0 means the caller has no registry to bound against, and the
// text is left untouched.
func CanonicalizeBareHandles(answer string, maxIndex int) string {
	if answer == "" || maxIndex <= 0 {
		return answer
	}
	var b strings.Builder
	last := 0
	prevEnd := -1         // end offset of the previous match
	prevIndexing := false // whether that match was skipped as indexing
	for _, loc := range bareHandleRE.FindAllStringSubmatchIndex(answer, -1) {
		start, end := loc[0], loc[1]
		adjacent := start == prevEnd
		n, err := strconv.Atoi(answer[loc[2]:loc[3]])
		if err != nil || n >= maxIndex {
			prevEnd, prevIndexing = end, false
			continue
		}
		skip, indexing := false, false
		switch {
		case end < len(answer) && (answer[end] == '(' || answer[end] == ':'):
			skip = true
		case adjacent && prevIndexing:
			skip, indexing = true, true
		case start > 0:
			c := answer[start-1]
			if c == '_' || c >= '0' && c <= '9' || c >= 'a' && c <= 'z' || c >= 'A' && c <= 'Z' {
				skip, indexing = true, true
			} else if c == ']' && !adjacent {
				skip = true
			}
		}
		prevEnd, prevIndexing = end, indexing
		if skip {
			continue
		}
		b.WriteString(answer[last:start])
		b.WriteString("[ID:")
		b.WriteString(strconv.Itoa(n))
		b.WriteString("]")
		last = end
	}
	b.WriteString(answer[last:])
	return b.String()
}

// refHandleRE matches a handle the model wrote with the tools' `ref` attribute
// name instead of "ID:" — "[ref=14]", `[ref="14"]`, "[ref: 14]", "(ref=14)" —
// including a group of them in one marker ("[ref=14, ref=15]").
var refHandleRE = regexp.MustCompile(`(?i)[\[(]\s*ref\s*[=:]?\s*"?[0-9]+"?(?:\s*,\s*ref\s*[=:]?\s*"?[0-9]+"?)*\s*[\])]`)

// CanonicalizeRefHandles rewrites a "[ref=n]" marker to the canonical "[ID:n]",
// so this package's `\[ID:(\d+)\]` scanner can resolve it.
//
// The tool results print each passage's handle as `ref="n"` (or `ref=n` on a
// claim line), and models sometimes copy that attribute into the marker. Such
// a marker is invisible to every citation scanner, server and client, so the
// passage never enters the reference and the answer renders with none.
//
// A group marker becomes one canonical marker per in-range handle. A handle
// naming a passage the registry never published (n >= maxIndex) is dropped
// from a group; a marker with no in-range handle stays as written. Unbracketed
// prose ("the ref=3 attribute") is left alone. maxIndex <= 0 means the caller
// has no registry to bound against, and the text is left untouched.
func CanonicalizeRefHandles(answer string, maxIndex int) string {
	if answer == "" || maxIndex <= 0 {
		return answer
	}
	return refHandleRE.ReplaceAllStringFunc(answer, func(m string) string {
		var b strings.Builder
		for _, num := range handleNumberRE.FindAllString(m, -1) {
			n, err := strconv.Atoi(num)
			if err != nil || n >= maxIndex {
				continue
			}
			b.WriteString("[ID:")
			b.WriteString(strconv.Itoa(n))
			b.WriteString("]")
		}
		if b.Len() == 0 {
			return m
		}
		return b.String()
	})
}

// CitedIDsFromMarkers maps the answer's [ID:n] handles back to chunk ids, in
// first-citation order, deduplicated. A handle naming a passage the registry
// never published is ignored. Returns nil when the answer carries no handle
// (or no registry is available), which is the caller's signal to fall back to
// the raw `chunk_id:` path.
func CitedIDsFromMarkers(answer string, registry *EvidenceRegistry) []string {
	if answer == "" || registry == nil {
		return nil
	}
	ids := registry.IDs()
	if len(ids) == 0 {
		return nil
	}
	seen := make(map[string]struct{})
	var out []string
	for _, m := range citedRefRE.FindAllStringSubmatch(answer, -1) {
		n, err := strconv.Atoi(m[1])
		if err != nil || n < 0 || n >= len(ids) {
			continue
		}
		id := ids[n]
		if _, dup := seen[id]; dup {
			continue
		}
		seen[id] = struct{}{}
		out = append(out, id)
	}
	return out
}

// ResolveCitations rewrites the answer's [ID:n] handles so they index the
// reference list the caller publishes, and returns the cited ids in that order.
//
// publishable is the id list (in order) the caller will ship as
// reference.chunks — already narrowed to the passages that resolved. The first
// passage the answer cites becomes [ID:0], the next new one [ID:1], and so on;
// a handle naming a passage absent from publishable is dropped rather than left
// pointing at a wrong index. This is the mechanical compaction that lets a run
// stamp run-level handles ("[ID:265]") while the answer ships "[ID:0]".
func ResolveCitations(answer string, registry *EvidenceRegistry, publishable []string) (string, []string) {
	if answer == "" || registry == nil || len(publishable) == 0 {
		return answer, nil
	}
	ids := registry.IDs()
	pos := make(map[string]int, len(publishable))
	for i, id := range publishable {
		if _, dup := pos[id]; !dup {
			pos[id] = i
		}
	}
	seen := make(map[int]struct{})
	var cited []string
	out := citedRefRE.ReplaceAllStringFunc(answer, func(m string) string {
		sub := citedRefRE.FindStringSubmatch(m)
		n, err := strconv.Atoi(sub[1])
		if err != nil || n < 0 || n >= len(ids) {
			return ""
		}
		k, ok := pos[ids[n]]
		if !ok {
			return ""
		}
		if _, dup := seen[k]; !dup {
			seen[k] = struct{}{}
			cited = append(cited, ids[n])
		}
		return fmt.Sprintf("[ID:%d]", k)
	})
	return out, cited
}
