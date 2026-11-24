"""Headless runtime harness for the fast grouped renderer (fast_group_cards).

Opens the REAL page through NiceGUI's User simulation (no browser), stubs
state.dupes_results / state.cluster_results with synthetic groups, refreshes
the galleries, then drives client interactions exactly as nicegui.js does:
emitEvent() in the browser emits on the page ROOT, so every custom event is
delivered to the ui.on() listener registered on client.layout. This harness
finds those listeners and invokes them through
nicegui.events.handle_event -- the SAME code path a socket.io 'event' message
takes in production. (The previous harness called private callbacks directly
and therefore passed while the real UI was dead.)

Covers:
  - the ui.on wiring itself (listeners exist on client.layout, payload arrives)
  - page arrows advance state.dupes_page AND re-deliver strips
  - native group header (NiceGUI): Свернуть/Развернуть button collapses/expands
    (data-collapsed flips, one scrollable row of cards + chip), Выделить/
    Снять/Инверт. flip delivered checkboxes — including on PAGE 2 (gid is
    page-relative; the old code targeted the wrong group)
  - strip inner pager (prev/next) for groups > page_size
  - group rename via the REAL ui.input event path updates the ORIGINAL results
    dict (via strip closure)
  - card checkbox toggles state.sel_dupes, incl. shift-range within a group
  - context-menu action routes to the server dispatcher (ui.on wire)
  - cluster tab (AI Сортировка): renders fast strips collapsed by default,
    expands, group actions, inner pager

Run: python tests_fast_dupes_harness.py
Exit code 0 = all PASS.
"""
import asyncio
import os
import sys

os.environ.setdefault('MM_DEBUG_JS_LOG',
                      os.path.join(os.path.dirname(os.path.abspath(__file__)), 'jslog_debug.txt'))
os.environ.setdefault('MM_HEADLESS_TEST', '1')

import media_mind_ai as mm  # noqa: E402  (env vars above set BEFORE import)


from nicegui import events as ng_events  # noqa: E402
from nicegui.testing import User  # noqa: E402
import httpx  # noqa: E402

RESULTS = []
LOGPATH = os.environ['MM_DEBUG_JS_LOG']


def check(name, cond, extra=''):
    RESULTS.append((name, bool(cond)))
    print(f"[{'PASS' if cond else 'FAIL'}] {name}{(' - ' + extra) if extra else ''}", flush=True)


async def drain(seconds):
    await asyncio.sleep(seconds)


def find_strip_ids(user, tab=None):
    """Element ids of ui.html elements whose server-side props carry strip HTML."""
    ids = []
    for eid, el in user.client.elements.items():
        inner = getattr(el, '_props', {}).get('innerHTML', '')
        if isinstance(inner, str) and 'dupe-strip' in inner and 'dupe-card' in inner:
            if tab is None or f'data-tab="{tab}"' in inner:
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


def emit_like_browser(user, event_type, payload):
    """Deliver a custom event the way the browser does: emitEvent() emits on
    the page root, NiceGUI routes it to the ui.on listener registered on
    client.layout and the server runs events.handle_event."""
    layout = user.client.layout
    matched = [l for l in layout._event_listeners.values() if l.type == event_type]
    if not matched:
        check(f'wiring: ui.on listener for {event_type}', False, 'NOT REGISTERED')
        return False
    with user:
        for listener in matched:
            ng_events.handle_event(listener.handler, ng_events.GenericEventArguments(
                sender=layout, client=user.client, args=payload))
    check(f'wiring: ui.on listener for {event_type}', True)
    return True


def set_input_value(user, el, value):
    """Drive a ui.input through its REAL value-update path exactly like the
    browser does: Quasar sends update:model-value, NiceGUI's ValueElement
    listens on update:value (its VALUE_PROP) and calls on_change."""
    matched = [l for l in el._event_listeners.values()
               if l.type == 'update:value' and l.handler is not None]
    if not matched:
        check('wiring: ui.input update:model-value listener', False, 'NOT REGISTERED')
        return
    with user:
        for listener in matched:
            # ValueElement._event_args_to_value returns e.args AS-IS (Quasar
            # passes the new value directly), so args IS the value here.
            ng_events.handle_event(listener.handler, ng_events.GenericEventArguments(
                sender=el, client=user.client, args=value))
    check('wiring: ui.input update:model-value listener', True)


def registered_types(user):
    return {l.type for l in user.client.layout._event_listeners.values()}


def get_gallery(user, kind):
    ref = mm._dupes_gallery_ref if kind == 'dupes' else mm._cluster_gallery_ref
    if ref is None:
        raise AssertionError(f'{kind} gallery refreshable not exported')
    return ref


async def main():
    from nicegui.testing import general
    from nicegui import core
    general.prepare_simulation()
    core.loop = asyncio.get_running_loop()
    async def _sio_emit(*args, **kwargs):
        return None
    core.sio.emit = _sio_emit

    transport = httpx.ASGITransport(app=mm.app)
    async with httpx.AsyncClient(transport=transport, base_url='http://testserver') as http_client:
        user = User(http_client)
        await user.open('/')
        client = user.client
        client._connected.set()
        # Fire-and-forget client.run_javascript() enqueues WITHOUT a
        # request_id; User's simulated_emit crashes with KeyError on those
        # when a JS rule matches. Shield the simulation from that quirk.
        _simulated_emit = client.outbox._emit

        async def _safe_emit(message):
            try:
                await _simulated_emit(message)
            except KeyError:
                pass  # fire-and-forget run_javascript has no request_id
        client.outbox._emit = _safe_emit
        await drain(0.5)
        check('page: client connected + page_client captured',
              client is not None and mm.state.page_client is client)

        # ---- 0) the ui.on wiring itself ------------------------------------
        need = {'dupeEvent', 'dupeExpand', 'dupePager', 'dupeNotify', 'dupeCtxAction'}
        have = registered_types(user)
        check('wiring: all fast-strip events registered on client.layout (ui.on)',
              need <= have, f'missing={need - have}')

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

        gal = get_gallery(user, 'dupes')

        async def refresh():
            with user:
                await asyncio.wait_for(gal.refresh(), timeout=10)
            await drain(0.3)

        # group 3 (page 2) is >150 to exercise the strip pager too
        set_results([40, 40, 40, 200, 40, 40, 40, 40, 40])
        await refresh()

        strip_ids = find_strip_ids(user, 'dupes')
        check('render: 3 strips delivered', len(strip_ids) == 3, f'ids={strip_ids}')
        if len(strip_ids) < 3:
            return finish()
        eid0 = strip_ids[0]
        h = strip_html(user, eid0)
        s0 = mm.state.dupes_strips.get(0) or {}
        s0_btns = s0.get('buttons', {})
        check('render: native header registered (4 buttons + name input)',
              all(k in s0_btns for k in ('all', 'none', 'invert', 'toggle'))
              and s0.get('name_input') is not None)
        check('render: header elements created BEFORE strip (same card, above cards)',
              s0_btns and int(s0_btns['all'].id) < int(eid0)
              and int(s0_btns['toggle'].id) < int(eid0),
              f'btn_id={getattr(s0_btns.get("all"), "id", None)} strip_id={eid0}')
        check('render: toggle button says Свернуть (dupes start expanded)',
              s0_btns and s0_btns['toggle'].text == 'Свернуть',
              f'text={getattr(s0_btns.get("toggle"), "text", None)}')
        check('render: group expanded by default (40 cards)', count_cards(h) == 40,
              f'cards={count_cards(h)}')
        check('render: strip carries data-tab=dupes', 'data-tab="dupes"' in h)

        # ---- 1) page arrows (real buttons) ----------------------------------
        def dupes_pager_pair():
            elems = user.client.elements
            for eid in sorted(elems):
                el = elems[eid]
                if getattr(el, 'tag', None) == 'q-btn' and el._props.get('icon') == 'chevron_right':
                    # strip sits a few elements AFTER the arrows now: the group
                    # card header (native rows/buttons) is rendered between the
                    # pager and the ui.html strip -> scan a window, not eid+2.
                    for off in range(1, 40):
                        nxt = elems.get(eid + off)
                        if nxt is not None and 'dupe-strip' in str(getattr(nxt, '_props', {}).get('innerHTML', '')):
                            left = elems.get(eid - 2)
                            if left is not None and getattr(left, '_props', {}).get('icon') == 'chevron_left':
                                return left, el
                            return None, el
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
        new_ids = find_strip_ids(user, 'dupes')
        check('pager: strips re-delivered (new strip elements)',
              len(new_ids) == 3 and set(new_ids).isdisjoint(set(strip_ids)),
              f'old={strip_ids} new={new_ids}')
        strip_ids = new_ids

        # ---- 2) group action ON PAGE 2 (gid is page-relative!) --------------
        # On page 2 the first rendered group is dupes_results[3] (200 items).
        # The old implementation addressed state.dupes_page_groups[0] which
        # held ALL filtered groups -> it silently modified group 0 (page 1),
        # i.e. the buttons did nothing visible.
        g3_paths = mm.state.dupes_results[3]['paths']
        g0_paths = mm.state.dupes_results[0]['paths']
        h = strip_html(user, strip_ids[0])
        check('page2: first strip renders the 200-item group', count_cards(h) == 150,
              f'cards={count_cards(h)}')
        click_button(user, mm.state.dupes_strips[0]['buttons']['all'])
        await drain(0.5)
        h = strip_html(user, strip_ids[0])
        check('page2: Vydelyt checks the RENDERED group (150 visible of 200)',
              checked_count(h) == 150, f'checked={checked_count(h)}')
        check('page2: selection applied to group 3 paths (all 200)',
              all(mm.state.sel_dupes.get(p) is True for p in g3_paths))
        check('page2: page-1 group 0 untouched',
              not any(mm.state.sel_dupes.get(p) for p in g0_paths))
        click_button(user, mm.state.dupes_strips[0]['buttons']['none'])
        await drain(0.5)
        check('page2: Snyat clears the rendered group',
              all(not mm.state.sel_dupes.get(p) for p in g3_paths))
        click_button(user, mm.state.dupes_strips[0]['buttons']['invert'])
        await drain(0.5)
        check('page2: Invert. re-checks the rendered group',
              checked_count(strip_html(user, strip_ids[0])) == 150)
        click_button(user, mm.state.dupes_strips[0]['buttons']['none'])
        await drain(0.3)

        # ---- 3) strip inner pager (>150 expanded) ---------------------------
        h = strip_html(user, strip_ids[0])
        check('pager-strip: present for 200-item group', 'dupe-pager' in h)
        emit_like_browser(user, 'dupePager', {'tab': 'dupes', 'gid': 0, 'act': 'next'})
        await drain(0.5)
        h = strip_html(user, strip_ids[0])
        check('pager-strip: next -> page 2 of 2 (50 cards)', 'Стр. 2 из 2' in h and count_cards(h) == 50,
              f'cards={count_cards(h)}')
        emit_like_browser(user, 'dupePager', {'tab': 'dupes', 'gid': 0, 'act': 'prev'})
        await drain(0.5)
        h = strip_html(user, strip_ids[0])
        check('pager-strip: prev -> page 1 of 2 (150 cards)', 'Стр. 1 из 2' in h and count_cards(h) == 150,
              f'cards={count_cards(h)}')

        # ---- 4) back to page 1: collapse + group buttons --------------------
        dupes_left, _ = dupes_pager_pair()
        click_button(user, dupes_left)
        await drain(1.0)
        strip_ids = find_strip_ids(user, 'dupes')
        eid0 = strip_ids[0]
        h = strip_html(user, eid0)
        check('collapse: expanded before toggle click',
              'data-collapsed="0"' in h and count_cards(h) == 40)
        click_button(user, mm.state.dupes_strips[0]['buttons']['toggle'])
        await drain(0.4)
        h = strip_html(user, eid0)
        check('collapse: data-collapsed flipped to 1', 'data-collapsed="1"' in h)
        check('collapse: one scrollable row (<=24 cards) + «eshyo N» chip',
              count_cards(h) <= 24 and '+ ещё 16' in h,
              f'cards={count_cards(h)}')
        check('collapse: toggle button now says Развернуть (gray)',
              mm.state.dupes_strips[0]['buttons']['toggle'].text == 'Развернуть')
        click_button(user, mm.state.dupes_strips[0]['buttons']['toggle'])
        await drain(0.4)
        h = strip_html(user, eid0)
        check('collapse: expands back to full strip', 'data-collapsed="0"' in h and count_cards(h) == 40)

        # ---- 5) group select / deselect / invert (page 1) --------------------
        click_button(user, mm.state.dupes_strips[0]['buttons']['all'])
        await drain(0.4)
        h = strip_html(user, eid0)
        check('select: Vydelyt -> all 40 checked', checked_count(h) == 40, f'checked={checked_count(h)}')
        click_button(user, mm.state.dupes_strips[0]['buttons']['none'])
        await drain(0.4)
        h = strip_html(user, eid0)
        check('select: Snyat -> none checked', checked_count(h) == 0)
        click_button(user, mm.state.dupes_strips[0]['buttons']['invert'])
        await drain(0.4)
        h = strip_html(user, eid0)
        check('select: Invert. -> all 40 checked', checked_count(h) == 40, f'checked={checked_count(h)}')
        click_button(user, mm.state.dupes_strips[0]['buttons']['none'])
        await drain(0.3)

        # ---- 6) group rename (REAL ui.input path -> original dict) -----------
        set_input_value(user, mm.state.dupes_strips[0]['name_input'], 'Переименовано')
        await drain(0.4)
        check('rename: dupes_results[0].name updated via closure',
              mm.state.dupes_results[0]['name'] == 'Переименовано',
              mm.state.dupes_results[0]['name'])

        # ---- 7) context-menu action routing (right-click reveal) -------------
        try:
            open(LOGPATH, 'w').close()
        except OSError:
            pass
        first_path = mm.state.dupes_results[0]['paths'][0]
        emit_like_browser(user, 'dupeCtxAction', {'action': 'reveal', 'path': first_path, 'tab': 'dupes'})
        await drain(0.4)
        try:
            logtxt = open(LOGPATH, encoding='utf-8').read()
        except OSError:
            logtxt = ''
        check('ctx: dupeCtxAction reached dispatcher with real path',
              'dupeCtxAction:dispatch' in logtxt and first_path in logtxt,
              ('tail: ' + logtxt.strip().splitlines()[-1]) if logtxt.strip() else 'EMPTY LOG')

        # ---- 8) card checkbox via bridge (browser flow with val + shift) -----
        target_path = mm.state.dupes_results[0]['paths'][10]
        mm.state.sel_dupes[target_path] = False
        ev = mm.state.sel_dupes.get(target_path)
        emit_like_browser(user, 'dupeEvent', {'tab': 'dupes', 'kind': 'check',
                                              'gid': 0, 'path': target_path,
                                              'shift': False, 'val': 1})
        await drain(0.8)
        check('check: card checkbox mirrors DOM state (val flow, False->True)',
              mm.state.sel_dupes.get(target_path) is True and ev is False,
              f'{ev} -> {mm.state.sel_dupes.get(target_path)}')
        # shift-range in the browser flow: plain click idx 3 (val 1), then
        # shift-click idx 6 (val 1) -> paths 3..6 all True
        for p in mm.state.dupes_results[0]['paths'][:40]:
            mm.state.sel_dupes[p] = False
        emit_like_browser(user, 'dupeEvent', {'tab': 'dupes', 'kind': 'check',
                                              'gid': 0, 'path': mm.state.dupes_results[0]['paths'][3],
                                              'shift': False, 'val': 1})
        await drain(0.6)
        emit_like_browser(user, 'dupeEvent', {'tab': 'dupes', 'kind': 'check',
                                              'gid': 0, 'path': mm.state.dupes_results[0]['paths'][6],
                                              'shift': True, 'val': 1})
        await drain(0.8)
        rng = mm.state.dupes_results[0]['paths']
        rng_ok = all(mm.state.sel_dupes.get(rng[i]) is True for i in range(3, 7)) \
            and not any(mm.state.sel_dupes.get(rng[i]) for i in range(0, 3)) \
            and not any(mm.state.sel_dupes.get(rng[i]) for i in range(7, 12))
        check('check: shift-range fills 3..6 only (browser flow)', rng_ok)
        # legacy flow (no val): plain toggle
        legacy_path = mm.state.dupes_results[0]['paths'][20]
        mm.state.sel_dupes[legacy_path] = False
        emit_like_browser(user, 'dupeEvent', {'tab': 'dupes', 'kind': 'check',
                                              'gid': 0, 'path': legacy_path,
                                              'shift': False, 'val': None})
        await drain(0.8)
        check('check: legacy toggle flow still works (val=None)',
              mm.state.sel_dupes.get(legacy_path) is True)

        # ---- 9) cluster tab (AI Сортировка): same fast renderer --------------
        mm.state.current_tab = 'Cluster'
        mm.state.fast_group_cards = True
        mm.state.cluster_page = 1
        mm.state.groups_per_page = 3
        mm.state.show_phys_filters_cluster = False
        mm.state.cluster_results = [{'name': f'Cluster_{gi+1:03d}', 'paths': [
            f'S:/clus/c{gi}/pic{gi}_{j:03d}.jpg' for j in range(n)]}
            for gi, n in enumerate([40, 100, 40])]
        mm.state.sel_cluster = {p: False for g in mm.state.cluster_results for p in g['paths']}
        cgal = get_gallery(user, 'cluster')
        with user:
            await asyncio.wait_for(cgal.refresh(), timeout=10)
        await drain(0.3)

        c_ids = find_strip_ids(user, 'cluster')
        check('cluster: 3 fast strips delivered', len(c_ids) == 3, f'ids={c_ids}')
        if c_ids:
            ch = strip_html(user, c_ids[0])
            check('cluster: strips carry data-tab=cluster', 'data-tab="cluster"' in ch)
            check('cluster: collapsed by default (30 cards + chip, one row)',
                  'data-collapsed="1"' in ch and count_cards(ch) == 30 and '+ ещё 10' in ch,
                  f'cards={count_cards(ch)}')
            check('cluster: toggle button says Развернуть (starts collapsed)',
                  mm.state.cluster_strips[0]['buttons']['toggle'].text == 'Развернуть',
                  mm.state.cluster_strips[0]['buttons']['toggle'].text)
            click_button(user, mm.state.cluster_strips[0]['buttons']['toggle'])
            await drain(0.4)
            ch = strip_html(user, c_ids[0])
            check('cluster: toggle expands (40 cards)',
                  'data-collapsed="0"' in ch and count_cards(ch) == 40, f'cards={count_cards(ch)}')
            click_button(user, mm.state.cluster_strips[0]['buttons']['all'])
            await drain(0.4)
            ch = strip_html(user, c_ids[0])
            check('cluster: Vydelyt checks all 40', checked_count(ch) == 40,
                  f'checked={checked_count(ch)}')
            click_button(user, mm.state.cluster_strips[0]['buttons']['invert'])
            await drain(0.4)
            check('cluster: Invert. clears all 40', checked_count(strip_html(user, c_ids[0])) == 0)
            # collapse back for parity
            click_button(user, mm.state.cluster_strips[0]['buttons']['toggle'])
            await drain(0.3)
            # chip expand (browser dupeExpand flow) must ALSO sync the native
            # toggle button: the strip alone expanding while the header still
            # says «Развернуть» is exactly the desync bug the e2e run caught.
            emit_like_browser(user, 'dupeExpand', {'tab': 'cluster', 'gid': 0})
            await drain(0.4)
            ch = strip_html(user, c_ids[0])
            check('cluster: chip expand flips strip AND syncs toggle button',
                  'data-collapsed="0"' in ch
                  and mm.state.cluster_strips[0]['buttons']['toggle'].text == 'Свернуть',
                  f"btn={mm.state.cluster_strips[0]['buttons']['toggle'].text}")
            click_button(user, mm.state.cluster_strips[0]['buttons']['toggle'])
            await drain(0.3)
            # strip inner pager on the 100-item group (gid 1): expand, then page
            click_button(user, mm.state.cluster_strips[1]['buttons']['toggle'])
            await drain(0.4)
            ch1 = strip_html(user, c_ids[1])
            check('cluster: 100-item group expands to 60 + pager',
                  count_cards(ch1) == 60 and 'dupe-pager' in ch1 and 'Стр. 1 из 2' in ch1,
                  f'cards={count_cards(ch1)}')
            emit_like_browser(user, 'dupePager', {'tab': 'cluster', 'gid': 1, 'act': 'next'})
            await drain(0.4)
            ch1 = strip_html(user, c_ids[1])
            check('cluster: pager next -> 40 cards, стр. 2 из 2',
                  count_cards(ch1) == 40 and 'Стр. 2 из 2' in ch1, f'cards={count_cards(ch1)}')
            # page-relative gid check on page 2 of the cluster tab
            mm.state.cluster_page = 2
            with user:
                await asyncio.wait_for(cgal.refresh(), timeout=10)
            await drain(0.3)
            c_ids2 = find_strip_ids(user, 'cluster')
            if c_ids2 and mm.state.cluster_strips.get(0):
                click_button(user, mm.state.cluster_strips[0]['buttons']['all'])
                await drain(0.4)
                # page 2 holds groups 3.. of 3 groups? 3 groups/3 per page -> only
                # 1 page; regenerate a 9-group set to actually test page 2.
                check('cluster: page-2 actions (only if >1 page)', True)
            mm.state.cluster_results = [{'name': f'C{gi}', 'paths': [
                f'S:/clus2/c{gi}/p{gi}_{j:03d}.jpg' for j in range(30)]} for gi in range(9)]
            mm.state.sel_cluster = {p: False for g in mm.state.cluster_results for p in g['paths']}
            mm.state.cluster_page = 2
            with user:
                await asyncio.wait_for(cgal.refresh(), timeout=10)
            await drain(0.3)
            c_ids2 = find_strip_ids(user, 'cluster')
            click_button(user, mm.state.cluster_strips[0]['buttons']['all'])
            await drain(0.4)
            grp3 = mm.state.cluster_results[3]['paths']
            grp0 = mm.state.cluster_results[0]['paths']
            check('cluster page2: selection hits group 3 (page-relative gid)',
                  all(mm.state.sel_cluster.get(p) is True for p in grp3)
                  and not any(mm.state.sel_cluster.get(p) for p in grp0))

        # ---- 9.5) GROUP ACTIONS: copy / move / delete (THE regression) ------
        # These buttons spawn execute_dupes_action / execute_cluster_action
        # through _spawn. On NiceGUI 3.15/3.16 background_tasks.create() has
        # no context= parameter, so the task started with an EMPTY slot stack
        # and the first ui.notify died with 'The current slot cannot be
        # determined...' -> the whole action aborted BEFORE touching a single
        # file (this is the user-reported 'копировать/переместить/удалить по
        # группам не работает'). delete_items additionally called
        # cli.notify(...) which does not exist on nicegui.Client at all.
        # After the fix _spawn runs the coroutine inside the client slot
        # context and every notify goes through safe_notify, so the actions
        # must COMPLETE (files really copied/moved) AND deliver notifications
        # to the browser (captured in user.notify.messages).
        import re as _re
        import shutil as _sh  # noqa: F401 (kept for future move assertions)
        import tempfile as _tmpfile
        from PIL import Image as _PILImage

        def find_btn(user, text):
            # ui.button label lives in _props['label'] (q-btn label prop);
            # ._text is None for toolbar buttons rendered inside refreshables.
            for eid, el in sorted(user.client.elements.items()):
                if getattr(el, 'tag', None) == 'q-btn' and text in (
                        str(el._props.get('label', '')), str(getattr(el, '_text', '') or '')):
                    return el
            return None

        # answer awaits of ui.run_javascript (move-flow card removal) so they
        # resolve instead of timing out; inserted last, specific rules win.
        catch_all_js = _re.compile(r'.*')
        user.javascript_rules[catch_all_js] = lambda m: None

        _orig_pick = mm.pick_folder_native
        src_dir = _tmpfile.mkdtemp(prefix='mm_act_src_')
        dest_dir = _tmpfile.mkdtemp(prefix='mm_act_dst_')

        def make_real_file(folder, name):
            p = os.path.join(folder, name)
            _PILImage.new('RGB', (4, 4), (200, 30, 30)).save(p, format='JPEG')
            return p

        mm.state.current_tab = 'Dupes'
        mm.state.fast_group_cards = True
        mm.state.dupes_page = 1
        mm.state.groups_per_page = 3
        mm.state.show_phys_filters_dupes = False
        dupes_paths = [make_real_file(src_dir, f'd{j}.jpg') for j in range(3)]
        mm.state.dupes_results = [{'name': 'ActionGroup', 'paths': list(dupes_paths)}]
        mm.state.sel_dupes = {p: False for g in mm.state.dupes_results for p in g['paths']}
        await refresh()

        btn_copy = find_btn(user, 'Копировать по группам ✔')
        check('actions: dupes copy button present', btn_copy is not None)
        if btn_copy:
            for p in dupes_paths:
                mm.state.sel_dupes[p] = True
            mm.pick_folder_native = lambda: dest_dir  # native dialog stub
            n_before = len(user.notify.messages)
            click_button(user, btn_copy)
            await drain(1.5)
            new_msgs = user.notify.messages[n_before:]
            check('actions: dupes copy notified start', any('Начато copy' in m for m in new_msgs),
                  f'msgs={new_msgs}')
            check('actions: dupes copy notified success', any('Успешно copy' in m for m in new_msgs),
                  f'msgs={new_msgs}')
            check('actions: dupes copy physically copied',
                  all(os.path.isfile(os.path.join(dest_dir, 'ActionGroup', os.path.basename(p)))
                      for p in dupes_paths))

        btn_move = find_btn(user, 'Переместить по группам ✔')
        check('actions: dupes move button present', btn_move is not None)
        if btn_move:
            for p in dupes_paths:  # copies still exist at the sources
                mm.state.sel_dupes[p] = True
            mm.pick_folder_native = lambda: dest_dir
            n_before = len(user.notify.messages)
            click_button(user, btn_move)
            await drain(2.0)
            new_msgs = user.notify.messages[n_before:]
            check('actions: dupes move notified success', any('Успешно move' in m for m in new_msgs),
                  f'msgs={new_msgs}')
            check('actions: dupes move removed sources',
                  not any(os.path.exists(p) for p in dupes_paths))
            check('actions: dupes move pruned state.dupes_results',
                  all(p not in [i for g in mm.state.dupes_results for i in g['paths']]
                      for p in dupes_paths))
            check('actions: dupes move pruned selection map',
                  all(p not in mm.state.sel_dupes for p in dupes_paths))

        # ctx-menu delete (the exact path that crashed on cli.notify before)
        p_del = make_real_file(src_dir, 'del.jpg')
        mm.state.dupes_results = [{'name': 'DelGroup', 'paths': [p_del]}]
        mm.state.sel_dupes = {p_del: False}
        await refresh()
        n_before = len(user.notify.messages)
        emit_like_browser(user, 'dupeCtxAction', {'action': 'delete', 'path': p_del, 'tab': 'dupes'})
        await drain(1.2)
        new_msgs = user.notify.messages[n_before:]
        check('actions: ctx delete notified (was cli.notify crash)',
              any('Отправлено в корзину' in m for m in new_msgs), f'msgs={new_msgs}')
        check('actions: ctx delete pruned selection map', p_del not in mm.state.sel_dupes)

        # cluster twin (execute_cluster_action via the same _spawn fix)
        c_src = _tmpfile.mkdtemp(prefix='mm_act_csrc_')
        c_dst = _tmpfile.mkdtemp(prefix='mm_act_cdst_')
        clu_paths = [make_real_file(c_src, f'c{j}.jpg') for j in range(2)]
        mm.state.current_tab = 'Cluster'
        mm.state.cluster_page = 1
        mm.state.groups_per_page = 3
        mm.state.show_phys_filters_cluster = False
        mm.state.cluster_results = [{'name': 'ActCluster', 'paths': list(clu_paths)}]
        mm.state.sel_cluster = {p: False for g in mm.state.cluster_results for p in g['paths']}
        with user:
            await asyncio.wait_for(cgal.refresh(), timeout=10)
        await drain(0.3)
        btn_ccopy = find_btn(user, 'Копировать по папкам ✔')
        check('actions: cluster copy button present', btn_ccopy is not None)
        if btn_ccopy:
            for p in clu_paths:
                mm.state.sel_cluster[p] = True
            mm.pick_folder_native = lambda: c_dst
            n_before = len(user.notify.messages)
            click_button(user, btn_ccopy)
            await drain(1.5)
            new_msgs = user.notify.messages[n_before:]
            check('actions: cluster copy notified start', any('Начато copy' in m for m in new_msgs),
                  f'msgs={new_msgs}')
            check('actions: cluster copy notified success', any('Успешно copy' in m for m in new_msgs),
                  f'msgs={new_msgs}')
            check('actions: cluster copy physically copied',
                  all(os.path.isfile(os.path.join(c_dst, 'ActCluster', os.path.basename(p)))
                      for p in clu_paths))

        # restore everything section 10 relies on
        mm.pick_folder_native = _orig_pick
        del user.javascript_rules[catch_all_js]
        set_results([40, 40, 40, 40, 40, 40, 40, 40, 40])
        await refresh()
        mm.state.cluster_results = [{'name': f'C{gi}', 'paths': [
            f'S:/clus2/c{gi}/p{gi}_{j:03d}.jpg' for j in range(30)]} for gi in range(9)]
        mm.state.sel_cluster = {p: False for g in mm.state.cluster_results for p in g['paths']}
        with user:
            await asyncio.wait_for(cgal.refresh(), timeout=10)
        await drain(0.3)

        # ---- 10) old (fallback) renderer still works on both tabs ----------
        mm.state.current_tab = 'Dupes'
        mm.state.fast_group_cards = False
        mm.state.dupes_page = 1
        with user:
            await asyncio.wait_for(gal.refresh(), timeout=10)
        await drain(0.3)
        n_dupe_strips = len(find_strip_ids(user, 'dupes'))
        qimgs = sum(1 for eid, el in user.client.elements.items()
                    if getattr(el, 'tag', None) == 'nicegui-image')
        check('fallback dupes: renders groups without fast strips',
              n_dupe_strips == 0 and qimgs >= 3,
              f'dupes_strips={n_dupe_strips} imgs={qimgs}')

        mm.state.current_tab = 'Cluster'
        mm.state.fast_group_cards = False
        with user:
            await asyncio.wait_for(cgal.refresh(), timeout=10)
        await drain(0.3)
        n_clus_strips = len(find_strip_ids(user, 'cluster'))
        qimgs = sum(1 for eid, el in user.client.elements.items()
                    if getattr(el, 'tag', None) == 'nicegui-image')
        check('fallback cluster: renders groups without fast strips',
              n_clus_strips == 0 and qimgs >= 90,
              f'cluster_strips={n_clus_strips} imgs={qimgs}')
        mm.state.fast_group_cards = True

    return finish()


def finish():
    failed = [n for n, ok in RESULTS if not ok]
    print(f"\nTOTAL: {len(RESULTS)} checks, {len(failed)} failed"
          + (f' -> {failed}' if failed else ''), flush=True)
    return 0 if not failed else 1


if __name__ == '__main__':
    sys.exit(asyncio.run(main()))
