# claudia-3d-mcp

Lets an agent on any machine use the studio's tools, peer to peer. No server of ours and no headless browser.

1. Open the studio with `?link=1` (or the Link switch on the Agents card). Switch on "Let it change her" if the agent may pose her.
2. Here, once: `npm install`
3. Press "Copy for another machine" in the studio and run what it gives, from the repository root:

       claude mcp add claudia-3d -- node mcp/claudia-3d-mcp/bin.js --room R --password P --host H

`CLAUDIA_ROOM`, `CLAUDIA_PASSWORD` and `CLAUDIA_HOST` work instead of the options. `--host` is the studio's key fingerprint: no other peer is trusted. The password is the secret; "New secret" in the studio replaces it.
