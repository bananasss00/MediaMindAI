"""Headless runtime harness for the fast dupes renderer (fast_group_cards).

Opens the REAL page through NiceGUI 3.10's User simulation (no browser),
stubs state.dupes_results with synthetic groups, refreshes the dupes gallery,
then drives client interactions exactly as nicegui.js does and asserts on the
HTML strings the server delivers to the client (what the browser renders).

Covers round-4 regressions:
  - page arrows advance state.dupes_page AND re-deliver strips (no
    "coroutine was never awaited")
  - strip header click collapses/expands (data-collapsed flips, <=24 cards)
  - group Выделить/Снять/Инверт. flip delivered checkboxes
  - context-menu action routes to the server dispatcher (js_events wire)
  - card checkbox toggles state.sel_dupes

Run: .venv/Scripts/python.exe tests_fast_dupes_harness.py
Exit code 0 = all PASS. Heavy AI engines load at import (~1-2 min, CPU only).
"""
import asyncio
import os
import sys

os.environ.setdefault('MM_DEBUG_JS_LOG',
                      os.path.join(os.path.dirname(os.path.abspath(__file__)), 'jslog_debug.txt'))
os.environ.setdefault('MM_HEADLESS_TEST', '1')

import media_mind_ai as mm  # noqa: E402  (env vars above set BEFORE import)


from nicegui import events as ng_events, ui  # noqa: E402
from nicegui.element_filter import ElementFilter  # noqa: E402
from nicegui.testing import User  # noqa: E402
import httpx  # noqa: E402

RESULTS = []
LOGPATH = os.environ['MM_DEBUG_JS_LOG']


def check(name, cond, extra=''):
    RESULTS.append((name, bool(cond)))
    print(f"[{'PASS' if cond else 'FAIL'}] {name}{(' - ' + extra) if extra else ''}", flush=True)


async def drain(seconds):
    await asyncio.sleep(seconds)


def find_strip_ids(user):
    """Element ids of ui.html elements whose server-side props carry strip HTML."""
    ids = []
    for eid, el in user.client.elements.items():
        inner = getattr(el, '_props', {}).get('innerHTML', '')
        if isinstance(inner, str) and 'dupe-strip' in inner and 'dupe-strip-header' in inner:
            ids.append(eid)
    return sorted(ids)


def strip_html(user, eid):
    return user.client.elements[eid]._props.get('innerHTML', '')


def count_cards(html):
    return html.count('<div class="dupe-card"')


def checked_count(html):
    return html.count('<input type="checkbox" class="dupe-ckbox" checked>')


def click_button(user, btn):
    """Simulate a client click on a ui.button exactly like nicegui.js does."""
    with user:
        for listener in btn._event_listeners.values():
            if listener.type == 'click' and listener.handler is not None:
                ng_events.handle_event(listener.handler, ng_events.GenericEventArguments(
                    sender=btn, client=user.client, args={}))


def get_gallery(user):
    """dupes_gallery_ui refreshable (page closure, exported via module hook)."""
    if mm._dupes_gallery_ref is not None:
        return mm._dupes_gallery_ref
    raise AssertionError('dupes_gallery_ui not exported (_dupes_gallery_ref None)')


async def main():
    # Prepare the same run-config ui.run() would provide (pytest fixtures do this).
    from nicegui.testing import general
    from nicegui import core
    general.prepare_simulation()
    core.loop = asyncio.get_running_loop()  # ui.run normally sets this
    # In-process simulation: no real socket.io server is attached; the User
    # harness patches outbox._emit itself. Stub sio.emit so enqueue/emit paths
    # that DO run (e.g. during page render before patch) don't raise.
    async def _sio_emit(*args, **kwargs):
        return None
    core.sio.emit = _sio_emit

    transport = httpx.ASGITransport(app=mm.app)
    async with httpx.AsyncClient(transport=transport, base_url='http://testserver') as http_client:
        user = User(http_client)
        await user.open('/')
        # The in-process simulation has no real socket.io connection, so
        # client.connected() would block until timeout; mark connected early —
        # outbox messages still enqueue and are inspected directly.
        client = user.client
        client._connected.set()
        await drain(0.5)
        check('page: client connected + page_client captured',
              client is not None and mm.state.page_client is client)
        bridge = mm.state.dupes_event_bridge
        check('page: js bridge present', bridge is not None)

        def set_results(groups_spec):
            mm.state.current_tab = 'Dupes'
            mm.state.fast_group_cards = True
            mm.state.dupes_page = 1
            mm.state.groups_per_page = 3
            mm.state.show_phys_filters_dupes = False
            mm.state.dupes_results = [{'name': f'Group_{gi+1:03d}', 'paths': [
                f'S:/dupe/g{gi}/item{gi}_{j:03d}.jpg' for j in range(n)]}
                for gi, n in enumerate(groups_spec)]
            mm.state.sel_dupes = {p: False for g in mm.state.dupes_results for p in g['paths']}

        gal = get_gallery(user)
        mm.state.fast_group_cards = False  # self-test must not re-run on every refresh

        async def refresh():
            # AwaitableResponse must be awaited IMMEDIATELY after creation —
            # do it right here (the inner render tasks gather to completion).
            with user:
                await asyncio.wait_for(gal.refresh(), timeout=5)
            await drain(0.3)

        set_results([40] * 9)
        await refresh()

        strip_ids = find_strip_ids(user)
        check('render: 3 strips delivered', len(strip_ids) == 3, f'ids={strip_ids}')
        if len(strip_ids) < 3:
            return finish()
        eid0 = strip_ids[0]
        h = strip_html(user, eid0)
        check('render: header ABOVE first card',
              0 <= h.find('dupe-strip-header') < h.find('<div class="dupe-card"'))
        check('render: group expanded by default (40 cards)', count_cards(h) == 40,
              f'cards={count_cards(h)}')

        # ---- 1) page arrows --------------------------------------------------
        # Identify the DUPES tab's pager buttons by element-id adjacency: every
        # gallery renders [chevron_left, label, chevron_right]; only the dupes
        # header's right arrow is immediately followed (element ids +2/+4) by a
        # ui.html strip (the first rendered group of the fast renderer).
        def dupes_pager_pair():
            elems = user.client.elements
            for eid in sorted(elems):
                el = elems[eid]
                if getattr(el, 'tag', None) == 'q-btn' and el._props.get('icon') == 'chevron_right':
                    nxt = elems.get(eid + 2)
                    if nxt is not None and 'dupe-strip' in str(getattr(nxt, '_props', {}).get('innerHTML', '')):
                        return elems.get(eid - 2), el
            return None, None
        dupes_left, dupes_right = dupes_pager_pair()
        check('pager: dupes chevron buttons identified',
              dupes_right is not None and getattr(dupes_left, '_props', {}).get('icon') == 'chevron_left',
              f'left={getattr(dupes_left, "id", None)} right={getattr(dupes_right, "id", None)}')
        page_before = mm.state.dupes_page
        click_button(user, dupes_right)
        await drain(1.0)
        check('pager: state.dupes_page advanced', mm.state.dupes_page == page_before + 1,
              f'{page_before} -> {mm.state.dupes_page}')
        new_ids = find_strip_ids(user)
        check('pager: strips re-delivered (new strip elements)',
              len(new_ids) == 3 and set(new_ids).isdisjoint(set(strip_ids)),
              f'old={strip_ids} new={new_ids}')
        # NOTE: after the right-arrow click the DOM was rebuilt; the previously
        # captured dupes_left element is stale (its listener lives on a removed
        # element). Re-resolve the pager pair before clicking left.
        dupes_left, _ = dupes_pager_pair()
        click_button(user, dupes_left)
        await drain(1.0)
        check('pager: left arrow returns a page', mm.state.dupes_page == page_before,
              f'now={mm.state.dupes_page}')
        strip_ids = find_strip_ids(user)
        eid0 = strip_ids[0]

        # ---- 2) header click -> collapse --------------------------------------
        h = strip_html(user, eid0)
        check('collapse: expanded before header click',
              'data-collapsed="0"' in h and count_cards(h) == 40)
        cb = getattr(bridge, '_dupe_header_cb')
        cb({'gid': 0})
        await drain(0.3)
        h = strip_html(user, eid0)
        check('collapse: data-collapsed flipped to 1', 'data-collapsed="1"' in h)
        check('collapse: <=24 cards + «eshyo N» chip', count_cards(h) <= 24 and '+ ещё 16' in h,
              f'cards={count_cards(h)}')
        cb({'gid': 0})
        await drain(0.3)
        h = strip_html(user, eid0)
        check('collapse: expands back to full strip', 'data-collapsed="0"' in h and count_cards(h) == 40)

        # ---- 3) group select / deselect / invert -------------------------------
        gab = getattr(bridge, '_dupe_group_action_cb')
        gab({'gid': 0, 'act': 'all'})
        await drain(0.3)
        h = strip_html(user, eid0)
        check('select: Vydelyt -> all 40 checked', checked_count(h) == 40, f'checked={checked_count(h)}')
        gab({'gid': 0, 'act': 'none'})
        await drain(0.3)
        h = strip_html(user, eid0)
        check('select: Snyat -> none checked', checked_count(h) == 0)
        gab({'gid': 0, 'act': 'invert'})
        await drain(0.3)
        h = strip_html(user, eid0)
        check('select: Invert. -> all 40 checked', checked_count(h) == 40, f'checked={checked_count(h)}')

        # ---- 4) context-menu action routing (right-click reveal) ---------------
        try:
            open(LOGPATH, 'w').close()
        except OSError:
            pass
        ctxcb = getattr(bridge, '_dupe_ctx_action_cb')
        first_path = mm.state.dupes_results[0]['paths'][0]
        ctxcb({'action': 'reveal', 'path': first_path})
        await drain(0.4)
        try:
            logtxt = open(LOGPATH, encoding='utf-8').read()
        except OSError:
            logtxt = ''
        check('ctx: dupeCtxAction reached dispatcher with real path',
              'dupeCtxAction:dispatch' in logtxt and first_path in logtxt,
              ('tail: ' + logtxt.strip().splitlines()[-1]) if logtxt.strip() else 'EMPTY LOG')

        # ---- 5) card checkbox via bridge ---------------------------------------
        # NOTE: after the pager round-trip we are on page 1 again (groups 0-2),
        # so group 0's first path is currently rendered; use it explicitly.
        ev = getattr(bridge, '_dupe_event_cb')
        # group 0's 25th card: currently HIDDEN (group collapsed to first 24 in
        # section 2) and unchecked — a clean False->True toggle assertion that
        # also proves hidden-card clicks work.
        target_path = mm.state.dupes_page_groups[0][24]
        mm.state.sel_dupes[target_path] = False  # deterministic pre-state (invert left it True)
        st0 = mm.state.sel_dupes.get(target_path)
        if not os.environ.get('MM_NO_CHECK_EVENT'):
            ev({'gid': 0, 'kind': 'check', 'path': target_path, 'shift': False})
        await drain(0.6)
        check('check: hidden-card checkbox toggles state.sel_dupes (False->True)',
              mm.state.sel_dupes.get(target_path) is True and st0 is False,
              f'{st0} -> {mm.state.sel_dupes.get(target_path)}')

    return finish()


def finish():
    failed = [n for n, ok in RESULTS if not ok]
    print(f"\nTOTAL: {len(RESULTS)} checks, {len(failed)} failed"
          + (f' -> {failed}' if failed else ''), flush=True)
    return 0 if not failed else 1


if __name__ == '__main__':
    sys.exit(asyncio.run(main()))
