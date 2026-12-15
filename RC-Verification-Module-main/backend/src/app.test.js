import request from 'supertest';
import app from './app.js';

describe('health endpoint', () => {
  test('reports that the backend is running', async () => {
    const response = await request(app).get('/health');

    expect(response.status).toBe(200);
    expect(response.body).toEqual({ status: 'ok' });
  });
});
