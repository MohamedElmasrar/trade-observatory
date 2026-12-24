// Closed-loop load: every virtual user sends its next request as soon as the previous one ends.
import http from 'k6/http';
import { Counter, Trend } from 'k6/metrics';
const timeouts = new Counter('timeouts');
const size = new Trend('response_bytes');
const routes = { overview: '/overview', risk: '/risk?limit=200', health: '/health' };
export const options = {
  vus: Number(__ENV.USERS), duration: __ENV.DURATION,
  summaryTrendStats: ['avg', 'med', 'p(90)', 'p(95)', 'p(99)', 'max', 'count'],
  // Always-true thresholds make k6 export the figures of each route.
  thresholds: Object.fromEntries(Object.keys(routes).flatMap((r) => [
    [`http_req_duration{name:${r}}`, ['max>=0']], [`response_bytes{name:${r}}`, ['max>=0']]])),
};
export default function () {
  for (const [name, path] of Object.entries(routes)) {
    const reply = http.get(__ENV.TARGET + path, { tags: { name }, timeout: '10s' });
    if (reply.error_code === 1050) timeouts.add(1);
    size.add(reply.body ? reply.body.length : 0, { name });
  }
}
export function handleSummary(data) { return { stdout: JSON.stringify(data.metrics) }; }
