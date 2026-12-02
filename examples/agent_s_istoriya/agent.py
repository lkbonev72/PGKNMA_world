"""Пример: агент, който следи съседите си чрез obs.history.

Ако армията на съсед до наша държава расте бързо, укрепваме тази държава.

    python -m empire.play examples/agent_s_istoriya bots:militarist bots:balanced bots:scientist
"""
from empire import Agent, Orders
from empire.bots import BalancedBot


class HistoryAgent(Agent):
    name = "Пазач"

    def reset(self, me, config):
        self.base = BalancedBot()        # икономиката и атаките вземаме от бота
        self.base.reset(me, config)

    def threat(self, obs, country_id, turns=5):
        """С колко са се увеличили чуждите дивизии около държавата за последните ходове."""
        if len(obs.history) <= turns:
            return 0
        now, before = obs.history[-1], obs.history[-1 - turns]
        grow = 0
        for n in obs.countries[country_id].neighbors:
            owner = now["owner"][n]
            if owner is not None and owner != obs.me:
                grow += now["divisions"][n] - before["divisions"][n]
        return grow

    def act(self, obs):
        o = self.base.act(obs)
        if obs.level < 2:
            return o
        cfg = obs.config
        danger = sorted(obs.my_countries, key=lambda c: -self.threat(obs, c.id))
        if danger and self.threat(obs, danger[0].id) >= 3:
            c = danger[0]
            o.build = {}                                     # строим само там, където е опасно
            n = int(min(obs.my.recruits // cfg.division_recruits, obs.my.tech // cfg.division_tech))
            if n > 0:
                o.build_divisions(c.id, n)
            if c.fort < cfg.max_fort_level and obs.my.tech > cfg.upgrade_cost("fort", c.fort) + 5 * n:
                o.upgrade(c.id, "fort")
        return o
