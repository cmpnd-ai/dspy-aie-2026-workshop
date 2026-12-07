# TODO

Things to ask the coding agent to do in this repo:

- [ ] The nested-section test fails. Find the cause and fix it.
- [ ] Support inline comments: `port = 8080  # default` should parse as `8080`.
- [ ] Support arrays: `hosts = ["a", "b"]` should parse as a list.
- [ ] Raise a clear error with the line number on a line that has no `=`.
- [ ] Support quoted strings that contain `=` or `#`: `url = "http://x?a=1#top"`.
- [ ] Add a `dump_config(dict) -> str` that writes the format back out, with a round-trip test.
